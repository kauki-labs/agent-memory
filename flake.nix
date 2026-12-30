{
  description = "agent-memory: Cluster-hosted Memory Seam v2";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});

      mkWorkspacePackage =
        pkgs: pname:
        pkgs.rustPlatform.buildRustPackage {
          inherit pname;
          version = "0.1.0";
          src = self;
          cargoLock.lockFile = ./Cargo.lock;
          cargoBuildFlags = [
            "--package"
            pname
          ];
          nativeBuildInputs = [
            pkgs.cmake
            pkgs.pkg-config
          ];
          buildInputs = [
            pkgs.aws-lc
            pkgs.openssl
          ];
          doCheck = false;
        };
    in
    {
      formatter = forAllSystems (pkgs: pkgs.nixfmt);

      packages = forAllSystems (
        pkgs:
        let
          memory-gateway = mkWorkspacePackage pkgs "memory-gateway";
          memory-embed = mkWorkspacePackage pkgs "memory-embed";
          memory-regularizer = mkWorkspacePackage pkgs "memory-regularizer";
          org-memory = mkWorkspacePackage pkgs "memory-cli";
          bge-small-en-v1-5 = import ./nix/bge-small-en-v1.5.nix { inherit pkgs; };
        in
        {
          inherit
            memory-gateway
            memory-embed
            memory-regularizer
            org-memory
            bge-small-en-v1-5
            ;
          default = memory-gateway;
        }
        // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
          gateway-image = import ./nix/gateway-image.nix {
            inherit pkgs memory-gateway;
          };
          embedder-image = import ./nix/embedder-image.nix {
            inherit pkgs memory-embed;
            modelDir = bge-small-en-v1-5;
          };
          regularizer-image = import ./nix/regularizer-image.nix {
            inherit pkgs memory-regularizer;
          };
        }
      );

      apps = forAllSystems (pkgs: {
        push-chart = {
          type = "app";
          program = toString (
            pkgs.writeShellScript "push-chart" ''
              set -euo pipefail
              REGISTRY="''${REGISTRY_URL:-ghcr.io/kauki-labs/charts}"
              TMP="$(mktemp -d)"
              trap 'rm -rf "$TMP"' EXIT
              ${pkgs.kubernetes-helm}/bin/helm package charts/agent-memory -d "$TMP"
              ${pkgs.kubernetes-helm}/bin/helm push "$TMP"/agent-memory-*.tgz "oci://$REGISTRY"
            ''
          );
        };
        push-image = {
          type = "app";
          program = toString (
            pkgs.writeShellScript "push-image" ''
              set -euo pipefail
              TARGET="''${1:?usage: push-image <gateway|embed|regularizer> <tag>}"
              TAG="''${2:?usage: push-image <gateway|embed|regularizer> <tag>}"
              REGISTRY="''${REGISTRY_URL:-ghcr.io/kauki-labs}"
              case "$TARGET" in
                gateway)     ATTR=".#packages.x86_64-linux.gateway-image"; NAME="memory-gateway" ;;
                embed)       ATTR=".#packages.x86_64-linux.embedder-image"; NAME="memory-embed" ;;
                regularizer) ATTR=".#packages.x86_64-linux.regularizer-image"; NAME="memory-regularizer" ;;
                *) echo "unknown image target: $TARGET" >&2; exit 2 ;;
              esac
              TARBALL="$(nix build "$ATTR" --no-link --print-out-paths)"
              ${pkgs.skopeo}/bin/skopeo --insecure-policy copy "docker-archive:$TARBALL" "docker://$REGISTRY/$NAME:$TAG"
            ''
          );
        };
      });

      devShells = forAllSystems (
        pkgs:
        let
          pgWithVector = pkgs.postgresql_19.withPackages (ps: [ ps.pgvector ]);
        in
        {
          default = pkgs.mkShell {
            packages = with pkgs; [
              cargo
              cargo-nextest
              clippy
              cmake
              kubernetes-helm
              nixfmt
              openssl
              pgWithVector
              pkg-config
              python3
              rustc
              rustfmt
              skopeo
              taplo
            ];
            PG_BIN_DIR = "${pgWithVector}/bin";
          };
        }
      );
    };
}
