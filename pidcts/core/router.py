import sqlite3


class FirmwareRouter:
    """
    Polymorphic controller that parses SQLite log headers on file import and
    dispatches operations to the correct scaling and filtering modules.
    """

    def __init__(self, db_path="blackbox_all.db"):
        self.db_path = db_path

    def detect_firmware_and_platform(self, log_id):
        """
        Reads headers from SQLite and returns (firmware, vehicle_type).
        Detects firmware: "BETAFLIGHT" or "INAV".
        Detects platform: "MULTIROTOR", "FIXED_WING", "ROVER", or "BOAT".
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Query log headers
        cursor.execute("SELECT name, value FROM headers WHERE log_id = ?", (log_id,))
        headers = dict(cursor.fetchall())
        conn.close()

        firmware_raw = headers.get("Firmware revision", "Betaflight").upper()
        firmware = "INAV" if "INAV" in firmware_raw else "BETAFLIGHT"

        # Detect platform type
        platform_raw = headers.get("Vehicle Config", "MULTIROTOR").upper()
        platform = "MULTIROTOR"
        if "WING" in platform_raw or "FIXED_WING" in platform_raw:
            platform = "FIXED_WING"
        elif "ROVER" in platform_raw:
            platform = "ROVER"
        elif "BOAT" in platform_raw:
            platform = "BOAT"

        return firmware, platform

