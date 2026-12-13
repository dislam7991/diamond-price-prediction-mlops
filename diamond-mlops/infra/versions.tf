# Stage 10. Terraform and the AWS provider are pinned exactly (docs/versions.md).
# .terraform.lock.hcl records the provider checksums; commit it, so every machine installs
# the same provider bytes.
terraform {
  required_version = "= 1.16.5"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "= 6.67.0"
    }
  }

  # Local state is fine for one person, one laptop. A team keeps state in an
  # S3 bucket instead (a `backend "s3"` block here), so everyone plans against the same state.
}

provider "aws" {
  region = var.region

  # Every resource this configuration creates carries the tag, so the bill and the
  # Resource Groups console can show what belongs to this project.
  default_tags {
    tags = {
      project = "diamond-mlops"
    }
  }
}
