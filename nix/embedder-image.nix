{
  pkgs,
  memory-embed,
  modelDir ? null,
}:
let
  modelContents = pkgs.lib.optional (modelDir != null) modelDir;
in
pkgs.dockerTools.buildLayeredImage {
  name = "ghcr.io/kauki-labs/memory-embed";
  tag = "latest";
  contents = [ memory-embed ] ++ modelContents;
  config = {
    User = "65532:65532";
    Entrypoint = [ "${memory-embed}/bin/memory-embed" ];
    ExposedPorts = {
      "8081/tcp" = { };
    };
    Env = [
      "EMBED_BIND_ADDR=0.0.0.0:8081"
      "EMBED_MODEL_DIR=/models/bge-small-en-v1.5"
      "EMBED_THREADS=2"
      "EMBED_MAX_BATCH=32"
      "EMBED_BACKEND=candle-bert"
    ];
  };
}
