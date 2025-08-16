#!/bin/bash

# Clean run script - archives previous run data and sets up clean environment
# Usage: ./clean_run.sh

echo "=== Clean Run Setup ===" # Always archive, never delete

# Create runs directory if it doesn't exist
mkdir -p runs

# Check if there's existing run data to archive
if [[ -d "data" ]] || [[ -d "logs" ]] || [[ -d "backups" ]] || [[ -f "dump.rdb" ]] || [[ -d "sklearn_model_cache_" ]] || [[ -f "redis_connection.txt" ]]; then
    # Create timestamp for this archive
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    ARCHIVE_NAME="run_${TIMESTAMP}"
    ARCHIVE_PATH="runs/${ARCHIVE_NAME}"

    echo "Archiving previous run data to ${ARCHIVE_PATH}..."
    mkdir -p "$ARCHIVE_PATH"

    # Move existing run artifacts to archive
    [[ -d "data" ]] && mv data "$ARCHIVE_PATH/"
    [[ -d "logs" ]] && mv logs "$ARCHIVE_PATH/"
    [[ -d "backups" ]] && mv backups "$ARCHIVE_PATH/"
    [[ -f "dump.rdb" ]] && mv dump.rdb "$ARCHIVE_PATH/"
    [[ -d "sklearn_model_cache_" ]] && mv sklearn_model_cache_ "$ARCHIVE_PATH/"
    [[ -f "redis_connection.txt" ]] && mv redis_connection.txt "$ARCHIVE_PATH/"
    [[ -d "split_data" ]] && mv split_data "$ARCHIVE_PATH/"

    # Create tar archive
    echo "Creating tar archive..."
    cd runs
    tar -czf "${ARCHIVE_NAME}.tar.gz" "${ARCHIVE_NAME}/"

    if [[ $? -eq 0 ]]; then
        echo "Archive created successfully: runs/${ARCHIVE_NAME}.tar.gz"
        rm -rf "${ARCHIVE_NAME}/"
        echo "Temporary directory removed"
    else
        echo "Error: Failed to create archive"
        exit 1
    fi
    cd ..
else
    echo "No existing run data found to archive"
fi

# Clean up any remaining artifacts
echo "Cleaning up any remaining artifacts..."
rm -f dump.rdb redis_connection.txt
rm -rf data logs backups sklearn_model_cache_ split_data

# Set up clean directory structure
echo "Setting up clean directory structure..."
mkdir -p data
mkdir -p logs/coordinator
mkdir -p logs/workers
mkdir -p logs/setup
mkdir -p backups

# Show archive status
if [[ -d "runs" ]] && [[ $(ls -A runs/ 2>/dev/null) ]]; then
    ARCHIVE_COUNT=$(ls -1 runs/*.tar.gz 2>/dev/null | wc -l)
    ARCHIVE_SIZE=$(du -sh runs/ 2>/dev/null | cut -f1)
    echo "Archived runs: $ARCHIVE_COUNT archives, total size: $ARCHIVE_SIZE"
fi

echo "=== Clean run setup complete ==="
echo "Ready to start fresh coordinator with: sbatch coordinator.sh"
