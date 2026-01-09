#!/bin/bash
# Build script for LPCMCI Rust

set -e

echo "=== LPCMCI Rust Build Script ==="

# Check for Rust
if ! command -v cargo &> /dev/null; then
    echo "Rust not found. Installing..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    source $HOME/.cargo/env
fi

# Check for maturin
if ! command -v maturin &> /dev/null; then
    echo "Installing maturin..."
    pip install maturin
fi

# Parse arguments
BUILD_TYPE="release"
FEATURES=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --debug)
            BUILD_TYPE="debug"
            shift
            ;;
        --cuda)
            FEATURES="$FEATURES,cuda"
            shift
            ;;
        --opencl)
            FEATURES="$FEATURES,opencl"
            shift
            ;;
        --all-gpu)
            FEATURES="$FEATURES,cuda,opencl"
            shift
            ;;
        --help)
            echo "Usage: $0 [options]"
            echo "Options:"
            echo "  --debug    Build debug version"
            echo "  --cuda     Enable CUDA support"
            echo "  --opencl   Enable OpenCL support"
            echo "  --all-gpu  Enable all GPU backends"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Remove leading comma from features
FEATURES="${FEATURES#,}"

echo "Build type: $BUILD_TYPE"
echo "Features: ${FEATURES:-python (default)}"

# Install system dependencies for linear algebra
if command -v apt-get &> /dev/null; then
    echo "Installing system dependencies (Debian/Ubuntu)..."
    sudo apt-get update
    sudo apt-get install -y libopenblas-dev liblapack-dev pkg-config
fi

if command -v dnf &> /dev/null; then
    echo "Installing system dependencies (Fedora/RHEL)..."
    sudo dnf install -y openblas-devel lapack-devel
fi

# Build
if [ "$BUILD_TYPE" = "release" ]; then
    if [ -n "$FEATURES" ]; then
        echo "Building release with features: $FEATURES"
        maturin develop --release --features "$FEATURES"
    else
        echo "Building release..."
        maturin develop --release
    fi
else
    if [ -n "$FEATURES" ]; then
        echo "Building debug with features: $FEATURES"
        maturin develop --features "$FEATURES"
    else
        echo "Building debug..."
        maturin develop
    fi
fi

echo ""
echo "=== Build Complete ==="
echo ""
echo "Test the installation with:"
echo "  python -c \"import lpcmci; print(lpcmci.get_gpu_info())\""
