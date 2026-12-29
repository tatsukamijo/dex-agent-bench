# Sourced before any Isaac Sim process: enters the Isaac Lab-Arena environment and puts our pinned yam_arena first.
# ROBOCURVE_ROOT: the folder with the Isaac Lab-Arena install; Isaac's caches go to its home/, off the quota'd real home.
_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); _root=${ROBOCURVE_ROOT:-/projects/work/yang-lab/users/tk3817/robocurve}
_tools=/projects/work/yang-lab/users/tk3817/sgs_rl
[ -d "$_repo/third_party/yam-isaac-lab-arena/yam_arena" ] || { echo "missing submodule: git submodule update --init third_party/yam-isaac-lab-arena" >&2; return 1; }
export HOME=$_root/home UV_CACHE_DIR=$_tools/cache/uv UV_PYTHON_INSTALL_DIR=$_tools/cache/uv_python
export XDG_CACHE_HOME=$HOME/.cache XDG_DATA_HOME=$HOME/.local/share XDG_CONFIG_HOME=$HOME/.config
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=N PYTHONUNBUFFERED=1 PATH=$_tools/bin:$PATH
export ARENA_DIR=$_root/IsaacLab-Arena; mkdir -p "$HOME"
source "$ARENA_DIR/yam.env"
export PYTHONPATH=$_repo/third_party/yam-isaac-lab-arena${PYTHONPATH:+:$PYTHONPATH}
