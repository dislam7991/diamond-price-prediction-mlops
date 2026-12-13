variable "region" {
  description = "AWS region for every resource. Use the region of your Stage 0 budget alert."
  type        = string
  default     = "us-east-1"
}

variable "bucket_name" {
  description = "S3 bucket for the DVC remote, MLflow artifacts, and model releases. Empty: diamond-mlops-<account-id>-<region>, which is unique."
  type        = string
  default     = ""
}

variable "image_uri" {
  description = "Release image for the first deploy, by digest: <repository-url>@sha256:<digest>. Empty: no Lambda function yet (first apply). Keep it in terraform.tfvars."
  type        = string
  default     = ""

  validation {
    condition     = var.image_uri == "" || can(regex("^[0-9]{12}\\.dkr\\.ecr\\.[a-z0-9-]+\\.amazonaws\\.com/[a-z0-9._/-]+(@sha256:[a-f0-9]{64}|:[A-Za-z0-9._-]+)$", var.image_uri))
    error_message = "image_uri must be an ECR image: <account>.dkr.ecr.<region>.amazonaws.com/<repo>@sha256:<digest> or :<tag>."
  }
}

variable "function_url_auth_type" {
  description = "NONE: anyone with the URL can call it (a short test window; destroy afterwards). AWS_IAM: callers sign requests with AWS credentials."
  type        = string
  default     = "NONE"

  validation {
    condition     = contains(["NONE", "AWS_IAM"], var.function_url_auth_type)
    error_message = "function_url_auth_type must be NONE or AWS_IAM."
  }
}

variable "memory_mb" {
  description = "Lambda memory. CPU grows with memory; 1,024 MB keeps a cold start of the model short."
  type        = number
  default     = 1024
}

variable "timeout_seconds" {
  description = "Longest request before Lambda stops it."
  type        = number
  default     = 30
}

variable "log_retention_days" {
  description = "Days CloudWatch keeps the function's logs. Short keeps storage near zero."
  type        = number
  default     = 7
}

variable "ci_user_name" {
  description = "Existing IAM user whose keys GitHub Actions uses (Stage 9). Empty: create the deploy policy but attach it to nobody."
  type        = string
  default     = ""
}
