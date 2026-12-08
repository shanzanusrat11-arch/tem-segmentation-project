default: build
    podman run --rm -e TEM_EPOCHS -v "$(pwd):/work" -w /work tem-segmentation-emps make submission

build:
    podman build -t tem-segmentation-emps .

pipeline: build
    podman run --rm -v "$(pwd):/work" -w /work tem-segmentation-emps make pipeline

full: build
    podman run --rm -e TEM_EPOCHS=100 -v "$(pwd):/work" -w /work tem-segmentation-emps make submission

check:
    podman run --rm -v "$(pwd):/work" -w /work tem-segmentation-emps make check

hrtem: build
    podman run --rm -v "$(pwd):/work" -w /work tem-segmentation-emps make hrtem-audit

report: build
    podman run --rm -v "$(pwd):/work" -w /work tem-segmentation-emps make report

reproduce: build
    podman run --rm -v "$(pwd):/work" -w /work tem-segmentation-emps make reproduce

analyze: build
    podman run --rm -v "$(pwd):/work" -w /work tem-segmentation-emps make analyze

presentation: build
    podman run --rm -v "$(pwd):/work" -w /work tem-segmentation-emps make presentation
