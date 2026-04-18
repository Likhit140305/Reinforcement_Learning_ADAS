import logging
import os
import platform
from logging.handlers import RotatingFileHandler, NTEventLogHandler
from typing import Optional

class ADASLogger:
    def __init__(self, name: str = "ADAS"):
        """
        Initialize ADAS logger with console, file, and Windows Event Log handlers.
        
        Args:
            name (str): Name of the logger (default: "ADAS")
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.INFO)
        
        # Prevent adding handlers multiple times
        if not self.logger.handlers:
            self._setup_handlers()

    def _setup_handlers(self):
        """Configure all logging handlers"""
        # Create logs directory if it doesn't exist
        os.makedirs('logs', exist_ok=True)
        
        # Common formatter for all handlers
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )

        # Console handler (all platforms)
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

        # File handler with rotation
        file_handler = RotatingFileHandler(
            'logs/adas_system.log',
            maxBytes=10*1024*1024,  # 10 MB
            backupCount=3,
            encoding='utf-8'
        )
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)

        # Windows Event Log handler if available
        if platform.system() == "Windows":
            try:
                event_log_handler = NTEventLogHandler("ADAS System")
                event_log_handler.setLevel(logging.ERROR)
                event_log_handler.setFormatter(formatter)
                self.logger.addHandler(event_log_handler)
            except (ImportError, AttributeError) as e:
                self.logger.warning(f"Could not setup Windows Event Log: {str(e)}")

    def log(self, message: str, level: Optional[str] = "info"):
        """
        Log a message with specified level.
        
        Args:
            message (str): Message to log
            level (str): Log level ('debug', 'info', 'warning', 'error', 'critical')
        """
        level = level.lower()
        if level == "debug":
            self.logger.debug(message)
        elif level == "info":
            self.logger.info(message)
        elif level == "warning":
            self.logger.warning(message)
        elif level == "error":
            self.logger.error(message)
        elif level == "critical":
            self.logger.critical(message)
        else:
            self.logger.info(message)  # Default to info for unknown levels

    def shutdown(self):
        """Clean up logging handlers"""
        for handler in self.logger.handlers:
            handler.close()
            self.logger.removeHandler(handler)