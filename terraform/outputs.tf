output "cloud_run_service_url" {
  description = "HTTPS endpoint URL of the deployed Cloud Run concierge service."
  value       = google_cloud_run_v2_service.concierge_service.uri
}

output "runtime_service_account_email" {
  description = "Email address of the least-privilege runtime service account."
  value       = google_service_account.concierge_runtime.email
}

output "artifact_registry_repository" {
  description = "Artifact Registry Docker repository path for pushing container builds."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.concierge_repo.repository_id}"
}

output "secret_manager_secret_id" {
  description = "Secret Manager resource ID storing the Gemini API key."
  value       = google_secret_manager_secret.gemini_api_key.id
}

output "artifacts_bucket_name" {
  description = "Cloud Storage bucket for session backups and evaluation reports."
  value       = google_storage_bucket.concierge_artifacts.name
}
