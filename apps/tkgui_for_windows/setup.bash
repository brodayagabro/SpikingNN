#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Использование: ./setup.bash [--install] [--build]

  --install  Установить SpikingNN[desktop] и PyInstaller в текущее окружение.
  --build    Собрать приложение в dist/SpikingNN_Simulator рядом со скриптом.
  -h, --help Показать справку.

Ключи можно совмещать: ./setup.bash --install --build
Требуется Python 3.10+. Используется python из PATH (или python3).
Для выбора интерпретатора: PYTHON=/path/to/python ./setup.bash --install --build
EOF
}

install_requested=0
build_requested=0
if (( $# == 0 )); then
    usage >&2
    exit 2
fi
for arg in "$@"; do
    case "$arg" in
        --install) install_requested=1 ;;
        --build) build_requested=1 ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Неизвестный ключ: %s\n' "$arg" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -n "${PYTHON:-}" ]]; then
    python_cmd="$PYTHON"
elif command -v python >/dev/null 2>&1; then
    python_cmd=python
else
    python_cmd=python3
fi
if ! command -v "$python_cmd" >/dev/null 2>&1; then
    printf 'Интерпретатор %s не найден. Укажите PYTHON=/path/to/python.\n' "$python_cmd" >&2
    exit 1
fi
# Resolve before changing directories, including a relative PYTHON path.
python_cmd=$("$python_cmd" -c '
import sys
if sys.version_info < (3, 10):
    sys.exit("Для настольного редактора требуется Python 3.10+.")
print(sys.executable)
')
if command -v cygpath >/dev/null 2>&1; then
    python_cmd=$(cygpath -u "${python_cmd%$'\r'}")
fi
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$script_dir/../.." && pwd)
cd -- "$script_dir"
printf 'Python: %s\n' "$python_cmd"

if (( install_requested )); then
    "$python_cmd" -m pip install --editable "${repo_dir}[desktop]" 'pyinstaller>=6.0'
    printf 'Зависимости установлены.\n'
fi

if (( build_requested )); then
    if ! "$python_cmd" - <<'PY'
import importlib
import sys

failed = []
for name in (
    "PyInstaller", "PyQt6.QtWidgets", "PyQt6.QtOpenGLWidgets",
    "pyqtgraph", "OpenGL", "imageio_ffmpeg", "SpikingNN",
):
    try:
        importlib.import_module(name)
    except (ImportError, OSError) as exc:
        failed.append(f"  {name}: {exc}")
if failed:
    sys.exit("Не удалось загрузить зависимости:\n" + "\n".join(failed))
PY
    then
        printf 'Подготовьте это окружение: bash "%s/setup.bash" --install\n' "$script_dir" >&2
        exit 1
    fi
    "$python_cmd" -m PyInstaller --noconfirm desktop.spec
    printf 'Сборка готова: %s/dist/SpikingNN_Simulator\n' "$script_dir"
fi
