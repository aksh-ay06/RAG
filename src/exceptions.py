class RepositoryException(Exception):
    """Base exception for repository-related errors."""


class PaperNotFound(RepositoryException):
    """Exception raised when paper data is not found."""


class PaperNotSaved(RepositoryException):
    """Exception raised when paper data is not saved."""


class ParsingException(Exception):
    """Base exception for parsing-related errors."""


class PDFParsingException(ParsingException):
    """Base exception for PDF parsing-related errors."""


class PDFValidationError(PDFParsingException):
    """The PDF itself is unusable (empty, not a PDF, over limits).

    Retrying cannot fix it, so ingestion treats it as a permanent failure.
    """


class PDFTooLargeError(PDFValidationError):
    """The PDF file exceeds the configured size limit."""


class PDFTooManyPagesError(PDFValidationError):
    """The PDF exceeds the configured page limit."""


class PDFDownloadException(Exception):
    """Base exception for PDF download-related errors."""


class PDFDownloadTimeoutError(PDFDownloadException):
    """Exception raised when PDF download times out."""


class PDFCacheException(Exception):
    """Exception raised for PDF cache-related errors."""


class OpenSearchException(Exception):
    """Base exception for OpenSearch-related errors."""


class SearchUnavailableError(OpenSearchException):
    """The search cluster could not answer (down, timing out, or erroring).

    Distinct from an empty result: callers must report an outage (HTTP 503), not
    "no relevant papers found".
    """


class ArxivAPIException(Exception):
    """Base exception for arXiv API-related errors."""


class ArxivAPITimeoutError(ArxivAPIException):
    """Exception raised when arXiv API request times out."""


class ArxivAPIRateLimitError(ArxivAPIException):
    """Exception raised when arXiv API rate limit is exceeded."""


class ArxivParseError(ArxivAPIException):
    """Exception raised when arXiv API response parsing fails."""


class MetadataFetchingException(Exception):
    """Base exception for metadata fetching pipeline errors."""


class PipelineException(MetadataFetchingException):
    """Exception raised during pipeline execution."""


class InvalidCredentials(Exception):
    """The caller sent credentials that are not valid."""


class LLMException(Exception):
    """Base exception for LLM-related errors."""


class OllamaException(LLMException):
    """Exception raised for Ollama service errors."""


class OllamaConnectionError(OllamaException):
    """Exception raised when cannot connect to Ollama service."""


class OllamaTimeoutError(OllamaException):
    """Exception raised when Ollama service times out."""


class LLMBusyError(OllamaException):
    """Too many answers are already being generated or waiting for a turn."""


# General application exceptions
class ConfigurationError(Exception):
    """Exception raised when configuration is invalid."""