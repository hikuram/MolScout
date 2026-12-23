ARG NGC_PYTORCH_TAG=26.07-py3
FROM nvcr.io/nvidia/pytorch:${NGC_PYTORCH_TAG}

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST="12.0" \
    CUPY_ACCELERATORS="cutensor,cub" \
    LD_LIBRARY_PATH="/opt/hpcx/ucx/lib:/opt/hpcx/ucc/lib:${LD_LIBRARY_PATH}"

ARG GPU4PYSCF_REF=v1.9.3
# Preserve the tested default. Set to 0 only for the optional MLIP-free main build.
ARG INSTALL_LEGACY_MLIP=1
# Colab backend integration mode baked into the image: optional | off | only
ARG MOLSCOUT_COLAB_MODE=optional
ENV MOLSCOUT_COLAB_MODE=${MOLSCOUT_COLAB_MODE}

RUN echo "ttf-mscorefonts-installer msttcorefonts/accepted-mscorefonts-eula select true" \
        | debconf-set-selections \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        fontconfig \
        gfortran \
        git \
        libblas-dev \
        liblapack-dev \
        pkg-config \
        coinor-libipopt1v5 \
        coinor-libipopt-dev \
        ttf-mscorefonts-installer \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt

# Install the common Python dependencies.
# PyTorch and its CUDA libraries are provided by the NGC base image.
RUN grep -v -E '^[[:space:]]*torch([<>=!~]|[[:space:]]|$)' \
        /tmp/requirements.txt > /tmp/requirements.ngc.txt \
    && if [ "${INSTALL_LEGACY_MLIP}" = "0" ]; then \
        sed -i -E '/^[[:space:]]*(orb-models|nvalchemi-toolkit-ops|upet|tblite)([[:space:]@<>=!~]|$)/d' /tmp/requirements.ngc.txt; \
    fi \
    && python3 -c "from importlib.metadata import version; print('torch==' + version('torch'))" \
        > /tmp/ngc-torch-constraint.txt \
    && echo "Using preinstalled NGC $(cat /tmp/ngc-torch-constraint.txt)" \
    && python3 -m pip install --no-cache-dir \
        -c /tmp/ngc-torch-constraint.txt \
        -r /tmp/requirements.ngc.txt

# CUDA libraries used by GPU4PySCF.
RUN python3 -m pip install --no-cache-dir \
        "cupy-cuda13x==14.1.1" \
        "cutensor-cu13==2.7.0" \
        "gpu4pyscf-libxc-cuda13x==0.8.1"

# Make the cuTENSOR wheel library available to the system linker.
RUN SITE_PACKAGES="$(python3 -c \
        'import site; print(" ".join(site.getsitepackages()))')" \
    && CUTENSOR_SO="$(find ${SITE_PACKAGES} \
        -name 'libcutensor.so*' -print -quit 2>/dev/null)" \
    && test -n "${CUTENSOR_SO}" \
    && dirname "${CUTENSOR_SO}" > /etc/ld.so.conf.d/cutensor.conf \
    && ldconfig

# Build GPU4PySCF for GeForce RTX 50-series Blackwell GPUs.
RUN git clone --depth 1 --branch "${GPU4PYSCF_REF}" \
        https://github.com/pyscf/gpu4pyscf.git /opt/gpu4pyscf \
    && cmake -S /opt/gpu4pyscf/gpu4pyscf/lib \
        -B /opt/gpu4pyscf/build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES="120-real" \
        -DBUILD_LIBXC=OFF \
    && cmake --build /opt/gpu4pyscf/build --parallel 4

# Optional Skala exchange-correlation backend.
# RUN python3 -m pip install --no-cache-dir skala

# Optional Streamlit interface.
RUN python3 -m pip install --no-cache-dir \
        streamlit \
        "chemiscope[streamlit]"

COPY . /opt/MolScout

ENV PYTHONPATH="/opt/gpu4pyscf:/opt/MolScout/app:/opt/MolScout/core:${PYTHONPATH}" \
    HF_HOME=/opt/MolScout/.cache/huggingface

# Cache fonts and OrbMol models for offline execution.
RUN fc-cache -f \
    && mkdir -p /root/.cache/matplotlib \
    && python3 -c "import matplotlib.pyplot" \
    && if [ "${INSTALL_LEGACY_MLIP}" = "1" ]; then \
        python3 -c "from orb_models.forcefield import pretrained; pretrained.orbmol_v2(device='cpu', precision='float64')" \
        && python3 -c "from orb_models.forcefield import pretrained; pretrained.orbmol_v1_conservative(device='cpu', precision='float64')"; \
    fi

# Preload pinned PET-OMol checkpoints because execution is offline.  When
# disabled, supply both model files in MOLSCOUT_UPET_CHECKPOINT_DIR yourself.
# The L checkpoint adds ~1 GB to the image, even though its UI option is OFF.
ARG PREFETCH_UPET_CHECKPOINTS=1
ENV MOLSCOUT_UPET_CHECKPOINT_DIR=/opt/MolScout/.cache/upet_models/models
RUN if [ "${INSTALL_LEGACY_MLIP}" = "1" ] && [ "${PREFETCH_UPET_CHECKPOINTS}" = "1" ]; then \
        python3 -c "from huggingface_hub import hf_hub_download; [hf_hub_download(repo_id='lab-cosmo/upet', filename='models/pet-omol-' + size + '-v1.0.0.ckpt', local_dir='/opt/MolScout/.cache/upet_models') for size in ('s', 'l')]" \
        && echo '9a78baeb288751490bb351371fc4df41505b7165b6f74ef2d61125d28fe3d298  /opt/MolScout/.cache/upet_models/models/pet-omol-s-v1.0.0.ckpt' | sha256sum -c - \
        && echo 'aba2ca84306e9c51abe9172df05fb950507391c5412716c9a81883c320500093  /opt/MolScout/.cache/upet_models/models/pet-omol-l-v1.0.0.ckpt' | sha256sum -c -; \
    fi

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_ETAG_TIMEOUT=1 \
    HF_HUB_DOWNLOAD_TIMEOUT=1

ENV SELLA_DISABLE_GPU=1

WORKDIR /workspace

CMD ["/bin/bash"]
