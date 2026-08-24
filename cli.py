import click
import subprocess
import sys
import os

@click.group()
def main():
    """PIDCTS: PID CLI Tuning Suite for FPV Telemetry Analysis."""
    pass

@main.command()
@click.option("--db", default="blackbox_all.db", help="Path to SQLite database to save logs.")
@click.option("--duration", default=10.0, help="Duration of simulated telemetry in seconds.")
def simulate(db, duration):
    """Generate realistic 2kHz simulated flight telemetry."""
    click.echo(f"Initializing simulation for {duration}s at 2kHz logging rate...")
    from pidcts.core.simulate import generate_telemetry_log
    generate_telemetry_log(db_path=db, duration_seconds=duration)
    click.echo("Simulation complete! Run 'python cli.py run' to view the telemetry.")

@main.command()
@click.option("-i", "--input", required=True, help="Path to raw BBL/TXT flight log file.")
@click.option("-o", "--output", default="blackbox_all.db", help="Path to SQLite database output.")
def parse(input, output):
    """Parse raw Betaflight/INAV blackbox flight logs into SQLite."""
    binary_name = "blackbox-parser"
    if sys.platform.startswith("win"):
        binary_name += ".exe"
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser_dir = os.path.join(base_dir, "blackbox-parser")
    parser_bin = os.path.join(parser_dir, "target", "release", binary_name)
    
    if not os.path.exists(parser_bin):
        click.echo("Rust parser binary not found. Triggering compilation...")
        try:
            subprocess.run(["cargo", "build", "--release"], cwd=parser_dir, check=True)
            click.echo("Rust parser binary compiled successfully!")
        except Exception as e:
            click.echo(f"Failed to compile Rust parser binary: {e}")
            sys.exit(1)
            
    click.echo(f"Parsing log file '{input}' into database '{output}'...")
    try:
        subprocess.run([parser_bin, "-i", input, "-o", output], check=True)
        click.echo("Log parsed successfully!")
    except subprocess.CalledProcessError as e:
        click.echo(f"Error executing log parser: {e}")
        sys.exit(1)

@main.command()
@click.option("--port", default=8501, help="Port to run Streamlit server on.")
def run(port):
    """Launch the reactive Streamlit dashboard."""
    click.echo(f"Starting PIDCTS Streamlit dashboard on port {port}...")
    
    app_path = os.path.join(os.path.dirname(__file__), "streamlit_app.py")
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", app_path,
            "--server.port", str(port),
            "--server.headless", "true"
        ], check=True)
    except KeyboardInterrupt:
        click.echo("\nStopping Streamlit server.")
    except Exception as e:
        click.echo(f"Error launching Streamlit: {e}")

@main.command(name="sync-presets")
@click.option("--db", default="presets_persistent.db", help="Path to SQLite presets database.")
def sync_presets(db):
    """Synchronize community tune and filter presets from Betaflight GitHub repository."""
    click.echo("Connecting to Betaflight Presets Repository...")
    from pidcts.core.database import OnlinePresetScraper
    scraper = OnlinePresetScraper(db_path=db)
    scraper.fetch_and_ingest_all_presets()
    click.echo(f"Synchronization complete! Presets stored in '{db}'.")

if __name__ == "__main__":
    main()

