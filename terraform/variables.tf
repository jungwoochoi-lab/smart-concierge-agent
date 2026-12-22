variable "project_id" {
  description = "Target Google Cloud project ID for deploying the Smart Concierge Agent."
  type        = string
}

variable "region" {
  description = "Primary Google Cloud region for Cloud Run, Artifact Registry, and Vertex AI."
  type        = string
  default     = "us-central1"
}

variable "service_name" {
  description = "Name of the Cloud Run service and associated resources."
  type        = string
  default     = "smart-concierge-agent"
}

variable "container_image" {
  description = "Full container image URI to deploy on Cloud Run (e.g., REGION-docker.pkg.dev/PROJECT/REPO/IMAGE:TAG)."
  type        = string
}

variable "environment" {
  description = "Deployment environment label (e.g., dev, staging, prod)."
  type        = string
  default     = "dev"
}

variable "flash_model" {
  description = "Gemini Flash model ID for fast triage, research, and summarization."
  type        = string
  default     = "gemini-3.8-flash"
}

variable "pro_model" {
  description = "Gemini Pro model ID for complex multi-constraint itinerary planning."
  type        = string
  default     = "gemini-4-argon"
}

variable "api_key_secret_id" {
  description = "Google Secret Manager secret ID storing the Gemini API key."
  type        = string
  default     = "concierge-gemini-api-key"
}

variable "min_instances" {
  description = "Minimum Cloud Run instances to keep warm."
  type        = number
  default     = 0
}

variable "max_instances" {
  description = "Maximum Cloud Run instances for autoscaling."
  type        = number
  default     = 5
}

variable "allow_unauthenticated" {
  description = "Whether to allow unauthenticated invocations on Cloud Run (keep false for production)."
  type        = bool
  default     = false
}
