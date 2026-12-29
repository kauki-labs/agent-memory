{
  pkgs,
  memory-gateway,
}:
pkgs.dockerTools.buildLayeredImage {
  name = "ghcr.io/kauki-labs/memory-gateway";
  tag = "latest";
  contents = [
    memory-gateway
    pkgs.cacert
  ];
  config = {
    User = "65532:65532";
    Entrypoint = [ "${memory-gateway}/bin/memory-gateway" ];
    ExposedPorts = {
      "8443/tcp" = { };
      "8444/tcp" = { };
    };
    Env = [
      "HUMAN_BIND_ADDR=0.0.0.0:8443"
      "SANDBOX_BIND_ADDR=0.0.0.0:8444"
      "SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt"
    ];
  };
}
