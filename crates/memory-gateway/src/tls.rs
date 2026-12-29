//! TLS and SPIFFE mTLS server helpers for `memory-gateway`.

use std::fs::File;
use std::future::Future;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use hyper::Request;
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder as HyperBuilder;
use rustls::RootCertStore;
use rustls::ServerConfig;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::server::WebPkiClientVerifier;
use tokio::net::TcpListener;
use tokio_rustls::TlsAcceptor;
use tower::Service;
use x509_parser::extensions::GeneralName;
use x509_parser::prelude::{FromDer, X509Certificate};

use crate::errors::GatewayError;

/// Verified SPIFFE URI SAN extracted strictly from a rustls-authenticated mTLS peer certificate.
///
/// Never constructed from HTTP headers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedClientSpiffe {
    /// Verified SPIFFE URI (e.g. `spiffe://example.org/runner/pilot`).
    pub san: String,
}

/// Build a rustls `ServerConfig` with server TLS and optional SPIFFE client-cert verification.
pub fn build_server_tls_config(
    cert_path: &Path,
    key_path: &Path,
    spiffe_ca_path: Option<&Path>,
) -> Result<Arc<ServerConfig>, GatewayError> {
    let certs = load_certs(cert_path)?;
    let key = load_private_key(key_path)?;
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());

    let builder = ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|err| GatewayError::InvalidInput(format!("TLS protocol config error: {err}")))?;

    let mut config = match spiffe_ca_path {
        Some(ca_path) => {
            let mut roots = RootCertStore::empty();
            for cert in load_certs(ca_path)? {
                roots.add(cert).map_err(|err| {
                    GatewayError::InvalidInput(format!("invalid SPIFFE CA cert: {err}"))
                })?;
            }
            let verifier = WebPkiClientVerifier::builder_with_provider(
                Arc::new(roots),
                Arc::new(rustls::crypto::aws_lc_rs::default_provider()),
            )
            .allow_unauthenticated()
            .build()
            .map_err(|err| {
                GatewayError::InvalidInput(format!("build SPIFFE client verifier: {err}"))
            })?;
            builder
                .with_client_cert_verifier(verifier)
                .with_single_cert(certs, key)
                .map_err(|err| {
                    GatewayError::InvalidInput(format!("invalid server TLS cert/key: {err}"))
                })?
        }
        None => builder
            .with_no_client_auth()
            .with_single_cert(certs, key)
            .map_err(|err| {
                GatewayError::InvalidInput(format!("invalid server TLS cert/key: {err}"))
            })?,
    };

    config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(Arc::new(config))
}

/// Extract the first `spiffe://` URI SAN from a verified peer leaf certificate.
#[must_use]
pub fn extract_spiffe_san(peer_certs: &[CertificateDer<'_>]) -> Option<VerifiedClientSpiffe> {
    let leaf = peer_certs.first()?;
    let (_, parsed) = X509Certificate::from_der(leaf.as_ref()).ok()?;
    let san_ext = parsed.subject_alternative_name().ok()??;
    for name in &san_ext.value.general_names {
        if let GeneralName::URI(uri) = name
            && uri.starts_with("spiffe://")
        {
            return Some(VerifiedClientSpiffe {
                san: (*uri).to_owned(),
            });
        }
    }
    None
}

/// Serve an Axum router over a TLS listener, attaching verified peer SPIFFE SANs to requests.
pub async fn serve_tls_listener<F>(
    listener: TcpListener,
    router: Router,
    tls_config: Arc<ServerConfig>,
    shutdown: F,
) -> anyhow::Result<()>
where
    F: Future<Output = ()> + Send + 'static,
{
    let acceptor = TlsAcceptor::from(tls_config);
    tokio::pin!(shutdown);

    loop {
        tokio::select! {
            () = &mut shutdown => {
                break;
            }
            accepted = listener.accept() => {
                let (stream, peer_addr) = match accepted {
                    Ok(pair) => pair,
                    Err(err) => {
                        tracing::warn!(error = %err, "TCP accept error");
                        continue;
                    }
                };
                let acceptor = acceptor.clone();
                let router = router.clone();
                tokio::spawn(async move {
                    let tls_stream = match acceptor.accept(stream).await {
                        Ok(s) => s,
                        Err(err) => {
                            tracing::debug!(%peer_addr, error = %err, "TLS handshake rejected");
                            return;
                        }
                    };
                    let verified_spiffe = tls_stream
                        .get_ref()
                        .1
                        .peer_certificates()
                        .and_then(extract_spiffe_san);

                    let io = TokioIo::new(tls_stream);
                    let service = hyper::service::service_fn(move |req: Request<hyper::body::Incoming>| {
                        let mut router = router.clone();
                        let spiffe = verified_spiffe.clone();
                        async move {
                            let mut req = req.map(Body::new);
                            if let Some(id) = spiffe {
                                req.extensions_mut().insert(id);
                            }
                            router.call(req).await
                        }
                    });

                    if let Err(err) = HyperBuilder::new(TokioExecutor::new())
                        .serve_connection_with_upgrades(io, service)
                        .await
                    {
                        tracing::debug!(%peer_addr, error = %err, "TLS HTTP connection closed");
                    }
                });
            }
        }
    }
    Ok(())
}

fn load_certs(path: &Path) -> Result<Vec<CertificateDer<'static>>, GatewayError> {
    let file = File::open(path).map_err(|err| {
        GatewayError::InvalidInput(format!("open TLS cert '{}': {err}", path.display()))
    })?;
    let mut reader = BufReader::new(file);
    let certs: Vec<CertificateDer<'static>> = rustls_pemfile::certs(&mut reader)
        .collect::<Result<_, _>>()
        .map_err(|err| {
            GatewayError::InvalidInput(format!("parse TLS cert '{}': {err}", path.display()))
        })?;
    if certs.is_empty() {
        return Err(GatewayError::InvalidInput(format!(
            "no PEM certificates found in '{}'",
            path.display()
        )));
    }
    Ok(certs)
}

fn load_private_key(path: &Path) -> Result<PrivateKeyDer<'static>, GatewayError> {
    let file = File::open(path).map_err(|err| {
        GatewayError::InvalidInput(format!("open TLS key '{}': {err}", path.display()))
    })?;
    let mut reader = BufReader::new(file);
    rustls_pemfile::private_key(&mut reader)
        .map_err(|err| {
            GatewayError::InvalidInput(format!("parse TLS key '{}': {err}", path.display()))
        })?
        .ok_or_else(|| {
            GatewayError::InvalidInput(format!("no private key found in '{}'", path.display()))
        })
}
