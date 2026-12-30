{
  pkgs,
  memory-regularizer,
}:
pkgs.dockerTools.buildLayeredImage {
  name = "ghcr.io/kauki-labs/memory-regularizer";
  tag = "latest";
  contents = [
    memory-regularizer
    pkgs.cacert
  ];
  config = {
    User = "65532:65532";
    Entrypoint = [ "${memory-regularizer}/bin/memory-regularizer" ];
    Env = [
      "SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt"
    ];
  };
}
