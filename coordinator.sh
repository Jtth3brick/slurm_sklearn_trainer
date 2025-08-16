#!/bin/bash
#SBATCH --job-name=train_coordinator
#SBATCH --account=ac_wolflab
#SBATCH --partition=savio3
#SBATCH --time=72:00:00
#SBATCH --output=logs/coordinator/coordinator_%j.out
#SBATCH --signal=SIGUSR1@1800  # Send signal 30 minutes before job ends

# Parse command line arguments
START_WORKERS=false
BACKUP_INTERVAL=3600 # 1 hour backup interval

while [[ $# -gt 0 ]]; do
    case $1 in
    --start-workers)
        START_WORKERS=true
        shift
        ;;
    --backup-interval)
        BACKUP_INTERVAL="$2"
        shift 2
        ;;
    *)
        echo "Unknown option $1"
        exit 1
        ;;
    esac
done

# Trap SIGUSR1 signal for pre-exit backup
trap 'echo "Received pre-exit signal. Creating final backup..."; create_final_backup; exit 0' SIGUSR1

echo "Starting coordinator"
echo "Start workers: $START_WORKERS"
echo "Backup interval: ${BACKUP_INTERVAL}s"

# Function to create regular timestamped backup
create_backup() {
    local timestamp=$(date +"%Y%m%d_%H%M%S")
    local backup_file="backups/redis_backup_${timestamp}.rdb"

    echo "Creating backup: $backup_file"
    if apptainer exec docker://redis:alpine redis-cli -h localhost --rdb "$backup_file" 2>/dev/null; then
        echo "Backup created successfully: $backup_file"

        # Keep only the 10 most recent backups
        cd backups
        ls -t redis_backup_*.rdb | tail -n +11 | xargs -r rm
        cd ..
    else
        echo "Warning: Backup failed at $(date)"
    fi
}

# Function to create final backup before job ends
create_final_backup() {
    local timestamp=$(date +"%Y%m%d_%H%M%S")
    local final_backup="backups/redis_final_${SLURM_JOB_ID}_${timestamp}.rdb"

    echo "Creating final backup: $final_backup"
    if apptainer exec docker://redis:alpine redis-cli -h localhost --rdb "$final_backup" 2>/dev/null; then
        echo "Final backup created successfully: $final_backup"
    else
        echo "Warning: Final backup failed"
    fi

    # Also trigger Redis BGSAVE for data directory
    apptainer exec docker://redis:alpine redis-cli -h localhost BGSAVE
}

# Start Redis using Apptainer
echo "Starting Redis server..."
apptainer exec \
    -B $(pwd)/redis.conf:/usr/local/etc/redis/redis.conf \
    -B $(pwd)/data:/data \
    -B $(pwd)/backups:/backups \
    docker://redis:alpine redis-server /usr/local/etc/redis/redis.conf &

echo "$(hostname):6379" >redis_connection.txt

# Wait for Redis to be ready
echo "Waiting for Redis to be ready..."
timeout=30
while ! apptainer exec docker://redis:alpine redis-cli -h localhost ping >/dev/null 2>&1; do
    sleep 1
    timeout=$((timeout - 1))
    if [ $timeout -eq 0 ]; then
        echo "Error: Redis failed to start within 30 seconds"
        exit 1
    fi
done
echo "Redis is ready!"

# Set up data and worker args queue
echo "Setting up argument queue..."
uv run setup_args.py >logs/setup/setup_$(date +%Y%m%d_%H%M%S).log 2>&1

# Start workers if requested
if [ "$START_WORKERS" = true ]; then
    echo "Submitting worker job array..."
    WORKER_JOB_ID=$(sbatch --parsable start_workers.sh)
    echo "Worker job submitted with ID: $WORKER_JOB_ID"
fi

# Create initial backup
create_backup
LAST_BACKUP=$(date +%s)

# Main monitoring loop
echo "Setup complete. Monitoring Redis and creating periodic backups..."

while true; do
    # Check backup interval
    CURRENT_TIME=$(date +%s)
    if [ $((CURRENT_TIME - LAST_BACKUP)) -ge $BACKUP_INTERVAL ]; then
        create_backup
        LAST_BACKUP=$CURRENT_TIME
    fi

    # Log queue status every 10 minutes
    if [ $((CURRENT_TIME % 600)) -eq 0 ]; then
        QUEUE_LENGTH=$(apptainer exec docker://redis:alpine redis-cli -h localhost llen model_queue 2>/dev/null || echo "unknown")
        MEMORY_USAGE=$(apptainer exec docker://redis:alpine redis-cli -h localhost info memory 2>/dev/null | grep used_memory_human | cut -d: -f2 | tr -d '\r')
        echo "Queue length: $QUEUE_LENGTH, Memory usage: $MEMORY_USAGE"
    fi

    sleep 60
done
