terraform {
  required_version = ">= 1.6.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  common_labels = {
    app         = var.service_name
    environment = var.environment
    managed_by  = "terraform"
  }

  required_apis = toset([
    "aiplatform.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudtrace.googleapis.com",
    "logging.googleapis.com",
    "run.googleapis.com",
    "secretmanager.googleapis.com",
  ])
}

# Enable required GCP APIs for ADK agent hosting, observability, and secret management
resource "google_project_service" "enabled_apis" {
  for_each           = local.required_apis
  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

# Dedicated least-privilege runtime service account for the concierge agent
resource "google_service_account" "concierge_runtime" {
  account_id   = "${var.service_name}-sa"
  display_name = "Smart Concierge Agent Runtime Service Account"
  description  = "Least-privilege identity for the Smart Travel & Lifestyle Concierge Agent."
}

resource "google_project_iam_member" "runtime_roles" {
  for_each = toset([
    "roles/aiplatform.user",
    "roles/cloudtrace.agent",
    "roles/logging.logWriter",
    "roles/secretmanager.secretAccessor",
  ])
  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.concierge_runtime.email}"
}

# Artifact Registry repository for container images
resource "google_artifact_registry_repository" "concierge_repo" {
  location      = var.region
  repository_id = "${var.service_name}-repo"
  description   = "Container registry for Smart Travel & Lifestyle Concierge Agent builds."
  format        = "DOCKER"
  labels        = local.common_labels

  depends_on = [google_project_service.enabled_apis]
}

# Google Secret Manager container for API key (secret version populated out-of-band, never in IaC)
resource "google_secret_manager_secret" "gemini_api_key" {
  secret_id = var.api_key_secret_id
  labels    = local.common_labels

  replication {
    auto {}
  }

  depends_on = [google_project_service.enabled_apis]
}

# Cloud Storage bucket for persistent session backups and evaluation reports
resource "google_storage_bucket" "concierge_artifacts" {
  name                        = "${var.project_id}-${var.service_name}-${var.environment}-artifacts"
  location                    = var.region
  uniform_bucket_level_access = true
  force_destroy               = false
  labels                      = local.common_labels

  versioning {
    enabled = true
  }

  lifecycle_rule {
    condition {
      age = 90
    }
    action {
      type = "Delete"
    }
  }
}

# Cloud Run v2 Service hosting the containerized ADK concierge agent
resource "google_cloud_run_v2_service" "concierge_service" {
  name     = var.service_name
  location = var.region
  ingress  = "INGRESS_TRAFFIC_ALL"
  labels   = local.common_labels

  template {
    service_account = google_service_account.concierge_runtime.email

    scaling {
      min_instance_count = var.min_instances
      max_instance_count = var.max_instances
    }

    containers {
      image = var.container_image

      resources {
        limits = {
          cpu    = "2"
          memory = "1Gi"
        }
      }

      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }

      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.region
      }

      env {
        name  = "GOOGLE_GENAI_USE_VERTEXAI"
        value = "TRUE"
      }

      env {
        name  = "USE_SECRET_MANAGER"
        value = "TRUE"
      }

      env {
        name  = "SECRET_MANAGER_API_KEY_NAME"
        value = google_secret_manager_secret.gemini_api_key.secret_id
      }

      env {
        name  = "CONCIERGE_FLASH_MODEL"
        value = var.flash_model
      }

      env {
        name  = "CONCIERGE_PRO_MODEL"
        value = var.pro_model
      }

      env {
        name  = "CONCIERGE_REQUIRE_HITL_FOR_BOOKINGS"
        value = "TRUE"
      }

      env {
        name = "GOOGLE_API_KEY"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.gemini_api_key.secret_id
            version = "latest"
          }
        }
      }
    }
  }

  depends_on = [
    google_project_service.enabled_apis,
    google_project_iam_member.runtime_roles,
  ]
}

resource "google_cloud_run_v2_service_iam_member" "public_invoker" {
  count    = var.allow_unauthenticated ? 1 : 0
  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_service.concierge_service.name
  role     = "roles/run.invoker"
  member   = "allUsers"
}
