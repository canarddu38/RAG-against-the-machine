from enum import Enum, auto
import sys


class LogType(Enum):
    """
    Enum representing different types of log messages.
    """
    DEFAULT = (auto(),)
    SUCCESS = (auto(),)
    ERROR = (auto(),)
    WARNING = (auto(),)
    INFO = auto()


def log_message(message: str, msg_type: LogType) -> None:
    """
    Log a message to the console with formatting depending on the log type.

    Args:
        message (str): The text message to log.
        msg_type (LogType): The severity/type of the message.
    """
    header = ""
    color = "\033[0m"
    out_file = sys.stdout
    match (msg_type):
        case LogType.SUCCESS:
            header = "GOOD"
            color = "\033[92m"
        case LogType.ERROR:
            header = "FAIL"
            color = "\033[91m"
            out_file = sys.stderr
        case LogType.WARNING:
            header = "WARN"
            color = "\033[93m"
            out_file = sys.stderr
        case LogType.INFO:
            header = "INFO"
            color = "\033[96m"
        case LogType.DEFAULT:
            header = "    "
            color = "\033[91m"
    print(f"[ {color}{header} \033[0m] {message}", file=out_file)


class LLMException(Exception):
    """
    Custom Exception to encapsulate errors from the LLM or standard RAG
    components.
    """
    def __init__(self, message: str) -> None:
        """
        Constructor wrapper for LLMException error message.
        """
        self.message = message
        super().__init__(message)

    def pretty_print(self) -> None:
        """
        Print the error message beautifully to the system error console.
        """
        log_message(self.message, LogType.ERROR)
