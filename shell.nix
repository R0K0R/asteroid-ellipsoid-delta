# Python environment for ellinv: `nix-shell` then `python -m pytest -q`
{ pkgs ? import <nixpkgs> { } }:
pkgs.mkShell {
  packages = [ (pkgs.python3.withPackages (p: [ p.numpy p.scipy p.pytest p.scikit-learn p.matplotlib ])) ];
}
