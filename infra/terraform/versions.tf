terraform {
  required_version = ">= 1.10"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }

  # Partial configuration: the state bucket and its region are passed to `terraform init`
  # (docs/ops.md), so no account-specific name is committed. S3 locks the state itself.
  backend "s3" {
    key          = "shopassist/terraform.tfstate"
    encrypt      = true
    use_lockfile = true
  }
}

provider "aws" {
  region = var.aws_region

  default_tags {
    tags = {
      Project = "shopassist"
    }
  }
}

data "aws_caller_identity" "current" {}
