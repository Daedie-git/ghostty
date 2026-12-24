# Keep the Vulkan build's resources and activation services out of the
# profile so it can be installed alongside the default Ghostty.
{
  ghostty,
  lib,
  makeDesktopItem,
  symlinkJoin,
  writeShellScriptBin,
}: let
  id = "com.mitchellh.ghostty-vulkan";
  # Actions have their own options. Plain +new-window targets the normal
  # Ghostty; use +new-window --class=com.mitchellh.ghostty-vulkan for this one.
  launcher = writeShellScriptBin "ghostty-vulkan" ''
    export GHOSTTY_RESOURCES_DIR=${ghostty}/share/ghostty
    # As in cli.action.detectIter, help is a fallback and -e starts the child.
    action=false
    for arg in "$@"; do
      case "$arg" in
        -e) action=false; break ;;
        +*|--version) action=true; break ;;
        --help|-h) action=true ;;
      esac
    done
    if ! $action; then
      set -- --class=${id} "$@"
    fi
    exec ${lib.getExe ghostty} "$@"
  '';
  exec = "${launcher}/bin/ghostty-vulkan --gtk-single-instance=true";
  desktop = makeDesktopItem {
    name = id;
    desktopName = "Ghostty (Vulkan)";
    inherit exec;
    startupWMClass = id;
    icon = "${ghostty}/share/icons/hicolor/512x512/apps/com.mitchellh.ghostty.png";
    categories = ["System" "TerminalEmulator"];
    # As in the default Ghostty's entry, for xdg-terminal-exec.
    extraConfig = {
      X-TerminalArgExec = "-e";
      X-TerminalArgTitle = "--title=";
      X-TerminalArgAppId = "--class=";
      X-TerminalArgDir = "--working-directory=";
      X-TerminalArgHold = "--wait-after-command";
    };
    actions.new-window = {
      name = "New Window";
      inherit exec;
    };
  };
in
  symlinkJoin {
    name = "ghostty-vulkan";
    paths = [launcher desktop];
    meta.mainProgram = "ghostty-vulkan";
  }
