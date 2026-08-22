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

if __name__ == "__main__":
    main()
