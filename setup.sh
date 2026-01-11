#!/bin/bash
# ============================================================
# Track A Pipeline - Setup Script
# Kharagpur Data Science Hackathon 2026
# ============================================================
#
# This script sets up the complete environment for running
# the Track A pipeline on Ubuntu 24.04 LTS (WSL2).
#
# Usage:
#   chmod +x setup.sh
#   ./setup.sh
#
# ============================================================

set -e  # Exit on error

echo "============================================================"
echo "Track A Pipeline - Environment Setup"
echo "============================================================"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print status
print_status() {
    echo -e "${GREEN}[✓]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[!]${NC} $1"
}

print_error() {
    echo -e "${RED}[✗]${NC} $1"
}

# ============================================================
# Step 1: Check Python version
# ============================================================
echo ""
echo "Step 1: Checking Python version..."

PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2)
PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d'.' -f1)
PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d'.' -f2)

if [ "$PYTHON_MAJOR" -ge 3 ] && [ "$PYTHON_MINOR" -ge 10 ]; then
    print_status "Python $PYTHON_VERSION detected (requires 3.10+)"
else
    print_error "Python 3.10+ required, found $PYTHON_VERSION"
    exit 1
fi

# ============================================================
# Step 2: Create virtual environment
# ============================================================
echo ""
echo "Step 2: Creating virtual environment..."

if [ -d ".venv" ]; then
    print_warning "Virtual environment already exists"
    read -p "Do you want to recreate it? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf .venv
        python3 -m venv .venv
        print_status "Virtual environment recreated"
    else
        print_status "Using existing virtual environment"
    fi
else
    python3 -m venv .venv
    print_status "Virtual environment created"
fi

# ============================================================
# Step 3: Activate virtual environment
# ============================================================
echo ""
echo "Step 3: Activating virtual environment..."

source .venv/bin/activate
print_status "Virtual environment activated"

# ============================================================
# Step 4: Upgrade pip
# ============================================================
echo ""
echo "Step 4: Upgrading pip..."

pip install --upgrade pip > /dev/null 2>&1
print_status "pip upgraded"

# ============================================================
# Step 5: Install dependencies
# ============================================================
echo ""
echo "Step 5: Installing dependencies..."
echo "       This may take a few minutes..."

pip install -r requirements.txt

print_status "Dependencies installed"

# ============================================================
# Step 6: Verify installations
# ============================================================
echo ""
echo "Step 6: Verifying installations..."

# Check pathway
python3 -c "import pathway; print(f'  Pathway: {pathway.__version__}')" 2>/dev/null && print_status "Pathway OK" || print_warning "Pathway not installed"

# Check torch
python3 -c "import torch; print(f'  PyTorch: {torch.__version__}')" 2>/dev/null && print_status "PyTorch OK" || print_warning "PyTorch not installed"

# Check transformers
python3 -c "import transformers; print(f'  Transformers: {transformers.__version__}')" 2>/dev/null && print_status "Transformers OK" || print_warning "Transformers not installed"

# Check sentence-transformers
python3 -c "import sentence_transformers; print(f'  Sentence-Transformers: {sentence_transformers.__version__}')" 2>/dev/null && print_status "Sentence-Transformers OK" || print_warning "Sentence-Transformers not installed"

# Check pandas
python3 -c "import pandas; print(f'  Pandas: {pandas.__version__}')" 2>/dev/null && print_status "Pandas OK" || print_warning "Pandas not installed"

# ============================================================
# Step 7: Create directories
# ============================================================
echo ""
echo "Step 7: Creating directories..."

mkdir -p data/novels
mkdir -p data/backstories
mkdir -p outputs
mkdir -p cache

print_status "Directories created"

# ============================================================
# Step 8: Check for sample data
# ============================================================
echo ""
echo "Step 8: Checking for sample data..."

if [ -d "../dataset/Books" ]; then
    print_status "Found dataset/Books directory"
    read -p "Copy sample novels to data/novels? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        cp ../dataset/Books/*.txt data/novels/ 2>/dev/null || true
        print_status "Sample novels copied"
    fi
else
    print_warning "No dataset/Books directory found"
    print_warning "Please add novel .txt files to data/novels/"
fi

# ============================================================
# Step 9: Check LLM availability
# ============================================================
echo ""
echo "Step 9: Checking LLM availability..."

# Check for OpenAI API key
if [ -n "$OPENAI_API_KEY" ]; then
    print_status "OpenAI API key found in environment"
else
    print_warning "No OPENAI_API_KEY environment variable"
fi

# Check for Ollama
if command -v ollama &> /dev/null; then
    print_status "Ollama found"
    ollama list 2>/dev/null || print_warning "Ollama not running"
else
    print_warning "Ollama not installed (optional)"
fi

# ============================================================
# Complete
# ============================================================
echo ""
echo "============================================================"
echo -e "${GREEN}Setup Complete!${NC}"
echo "============================================================"
echo ""
echo "To run the pipeline:"
echo ""
echo "  1. Activate the environment:"
echo "     source .venv/bin/activate"
echo ""
echo "  2. Add your data:"
echo "     - Novels to data/novels/"
echo "     - Backstories to data/backstories/"
echo ""
echo "  3. Run the pipeline:"
echo "     python run_pipeline.py --verbose"
echo ""
echo "  4. Check results:"
echo "     cat outputs/results.csv"
echo ""
echo "============================================================"
