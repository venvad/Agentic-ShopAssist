variable "aws_region" {
  description = "Region for every resource."
  type        = string
  default     = "us-east-1"
}

variable "github_subject_prefix" {
  description = "The repository's OIDC subject prefix: sub_claim_prefix from `gh api repos/OWNER/REPO/actions/oidc/customization/sub`."
  type        = string

  validation {
    condition     = startswith(var.github_subject_prefix, "repo:")
    error_message = "github_subject_prefix must start with repo:"
  }
}

variable "hosted_zone_name" {
  description = "Route 53 public hosted zone that holds domain_name, for example example.com."
  type        = string
}

variable "domain_name" {
  description = "Hostname the app is served on, for example shop.example.com."
  type        = string
}

variable "qdrant_url" {
  description = "Qdrant Cloud cluster URL (its API key goes in the app secret)."
  type        = string
}

variable "alarm_email" {
  description = "Email address that receives CloudWatch alarms (confirm the SNS subscription once)."
  type        = string
}

variable "image_tag" {
  description = "Image tag the task definitions start with; deploys replace it with the git SHA."
  type        = string
  default     = "initial"
}

variable "desired_count" {
  description = "Tasks per service: 0 until the database is set up, 2 for availability across AZs."
  type        = number
  default     = 1
}

variable "api_cpu" {
  description = "API task CPU units (1024 = 1 vCPU)."
  type        = number
  default     = 512
}

variable "api_memory" {
  description = "API task memory in MiB; sized in docs/decisions.md (Infrastructure & Operations)."
  type        = number
  default     = 2048
}

variable "ui_cpu" {
  description = "UI task CPU units (1024 = 1 vCPU)."
  type        = number
  default     = 256
}

variable "ui_memory" {
  description = "UI task memory in MiB; sized in docs/decisions.md (Infrastructure & Operations)."
  type        = number
  default     = 512
}

variable "daily_llm_budget_usd" {
  description = "LLM spend in a day (llm.cost_usd) above which an alarm fires."
  type        = number
  default     = 5
}
