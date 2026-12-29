{ pkgs }:
let
  rev = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a";
  baseUrl = "https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/${rev}";

  configJson = pkgs.fetchurl {
    url = "${baseUrl}/config.json";
    hash = "sha256-CU+OiRuTLyAAySz8ZjusTGIGn12K9bUnjEMGrvMIR1A=";
  };
  tokenizerJson = pkgs.fetchurl {
    url = "${baseUrl}/tokenizer.json";
    hash = "sha256-0kGmDV6PBMwbKz6e96SSGye/Um2fYFCrkPkmeh+eXGY=";
  };
  modelSafetensors = pkgs.fetchurl {
    url = "${baseUrl}/model.safetensors";
    hash = "sha256-PJ8xZlRHyJEVF2IHYiANIkWiUY1ucgisx4zZ2zF+Ia0=";
  };
in
pkgs.runCommand "bge-small-en-v1.5-${builtins.substring 0 12 rev}" { } ''
  mkdir -p "$out/models/bge-small-en-v1.5"
  cp "${configJson}" "$out/models/bge-small-en-v1.5/config.json"
  cp "${tokenizerJson}" "$out/models/bge-small-en-v1.5/tokenizer.json"
  cp "${modelSafetensors}" "$out/models/bge-small-en-v1.5/model.safetensors"
  chmod 0444 "$out/models/bge-small-en-v1.5/"*
''
