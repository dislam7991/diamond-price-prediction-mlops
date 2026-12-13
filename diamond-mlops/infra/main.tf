# Stage 10: the diamond API on AWS Lambda, built from code.
# Order: apply once with no image (bucket, repository, role, logs), push the
# release image, then apply again with image_uri set (function and URL). `terraform destroy`
# removes everything, including the images and the bucket contents.

data "aws_caller_identity" "current" {}

locals {
  account_id    = data.aws_caller_identity.current.account_id
  bucket_name   = var.bucket_name != "" ? var.bucket_name : "diamond-mlops-${local.account_id}-${var.region}"
  function_name = "diamond-api"
  function_arn  = "arn:aws:lambda:${var.region}:${local.account_id}:function:${local.function_name}"
  # The Stage 8 release image holds one export here; the Lambda handler loads it (X-5).
  model_bundle    = "/models/champion"
  deploy_function = var.image_uri != ""
}

# --- S3: the DVC remote (dvc/), MLflow artifacts (mlflow/), and model releases (releases/vN/) ---

resource "aws_s3_bucket" "data" {
  bucket = local.bucket_name
  # destroy deletes the objects too. Your laptop keeps the data and the DVC cache.
  force_destroy = true
}

# No public access, whatever a later policy or ACL says.
resource "aws_s3_bucket_public_access_block" "data" {
  bucket                  = aws_s3_bucket.data.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# Encryption at rest. S3 encrypts new objects with SSE-S3 by default; writing it here makes
# the choice visible in review.
resource "aws_s3_bucket_server_side_encryption_configuration" "data" {
  bucket = aws_s3_bucket.data.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

# --- ECR: the private image repository that Stage 7 created by hand ---

resource "aws_ecr_repository" "api" {
  name = "diamond-api"
  # Tags name commits and are pushed once. Deploys name a digest, which cannot move.
  image_tag_mutability = "MUTABLE"
  # destroy deletes the images too.
  force_delete = true

  image_scanning_configuration {
    scan_on_push = true
  }
}

# Storage costs per GB-month: keep the 10 newest images, enough to roll back.
resource "aws_ecr_lifecycle_policy" "api" {
  repository = aws_ecr_repository.api.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the 10 newest images"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 10
      }
      action = { type = "expire" }
    }]
  })
}

# Lambda pulls the image with this repository policy, so the function's own role stays
# logs-only. It is the minimum same-account policy in the AWS Lambda container guide, the
# statement Lambda adds by itself when the caller may change repository policies. Written
# here, `terraform plan` shows it and nothing outside Terraform edits the repository.
resource "aws_ecr_repository_policy" "lambda_pull" {
  repository = aws_ecr_repository.api.name
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "LambdaECRImageRetrievalPolicy"
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
      Action    = ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"]
    }]
  })
}

# --- CloudWatch logs and the function's role ---

resource "aws_cloudwatch_log_group" "api" {
  name              = "/aws/lambda/${local.function_name}"
  retention_in_days = var.log_retention_days
}

# A role, not a user: Lambda receives short-lived credentials for it on every start.
resource "aws_iam_role" "lambda" {
  name = "${local.function_name}-lambda"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

# Least privilege: write to its own log group, nothing else. No S3, no ECR, no registry.
resource "aws_iam_role_policy" "lambda_logs" {
  name = "write-own-logs"
  role = aws_iam_role.lambda.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
      Resource = "${aws_cloudwatch_log_group.api.arn}:*"
    }]
  })
}

# --- Lambda: the release image, started by the runtime interface client ---

resource "aws_lambda_function" "api" {
  count = local.deploy_function ? 1 : 0

  function_name = local.function_name
  role          = aws_iam_role.lambda.arn
  package_type  = "Image"
  image_uri     = var.image_uri
  # Build the image for the same CPU (Makefile PLATFORM=linux/amd64).
  architectures = ["x86_64"]
  memory_size   = var.memory_mb
  timeout       = var.timeout_seconds

  # The image's own command runs uvicorn (Stages 7 and 8). Lambda starts the runtime
  # interface client instead, which imports api/lambda_handler.py and calls `handler`.
  image_config {
    entry_point = ["/opt/venv/bin/python", "-m", "awslambdaric"]
    command     = ["api.lambda_handler.handler"]
  }

  environment {
    variables = {
      DIAMOND_MODEL_BUNDLE = local.model_bundle
    }
  }

  logging_config {
    log_format = "Text"
    log_group  = aws_cloudwatch_log_group.api.name
  }

  # After the first deploy, CD (cd.yml) and scripts/deploy_lambda.sh choose the image.
  # Terraform keeps the function; it does not undo a deploy on the next apply.
  lifecycle {
    ignore_changes = [image_uri]
  }

  depends_on = [
    aws_iam_role_policy.lambda_logs,
    aws_ecr_repository_policy.lambda_pull,
  ]
}

# A public HTTPS address for the function. With NONE, the AWS provider also adds the two
# resource-policy statements AWS requires since October 2025 (lambda:InvokeFunctionUrl and
# lambda:InvokeFunction through the URL only). It adds them only when it creates the URL
# (provider 6.67.0, resourceFunctionURLCreate), so a change of auth type replaces the URL:
# AWS_IAM to NONE then gets the statements too. The replaced URL has a new address.
resource "terraform_data" "url_auth" {
  input = var.function_url_auth_type
}

resource "aws_lambda_function_url" "api" {
  count = local.deploy_function ? 1 : 0

  function_name      = aws_lambda_function.api[0].function_name
  authorization_type = var.function_url_auth_type

  lifecycle {
    replace_triggered_by = [terraform_data.url_auth]
  }
}

# --- The deploy policy for GitHub Actions (cd.yml) ---

resource "aws_iam_policy" "ci_deploy" {
  name        = "diamond-ci-deploy"
  description = "Push release images, read model releases, and update the diamond Lambda function"
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "EcrLogin"
        Effect   = "Allow"
        Action   = "ecr:GetAuthorizationToken"
        Resource = "*"
      },
      {
        Sid    = "EcrPushPull"
        Effect = "Allow"
        Action = [
          "ecr:DescribeRepositories",
          "ecr:BatchCheckLayerAvailability",
          "ecr:InitiateLayerUpload",
          "ecr:UploadLayerPart",
          "ecr:CompleteLayerUpload",
          "ecr:PutImage",
          "ecr:BatchGetImage",
          "ecr:GetDownloadUrlForLayer",
        ]
        Resource = aws_ecr_repository.api.arn
      },
      {
        Sid      = "ReadModelReleases"
        Effect   = "Allow"
        Action   = "s3:GetObject"
        Resource = "${aws_s3_bucket.data.arn}/releases/*"
      },
      {
        Sid       = "ListModelReleases"
        Effect    = "Allow"
        Action    = "s3:ListBucket"
        Resource  = aws_s3_bucket.data.arn
        Condition = { StringLike = { "s3:prefix" = ["releases/*"] } }
      },
      {
        Sid    = "DeployFunction"
        Effect = "Allow"
        Action = [
          "lambda:UpdateFunctionCode",
          "lambda:GetFunction",
          "lambda:GetFunctionConfiguration",
          "lambda:GetFunctionUrlConfig",
          # Only for an AWS_IAM URL: the deploy's signed /health check.
          "lambda:InvokeFunctionUrl",
          "lambda:InvokeFunction",
        ]
        Resource = local.function_arn
      },
    ]
  })
}

resource "aws_iam_user_policy_attachment" "ci_deploy" {
  count = var.ci_user_name != "" ? 1 : 0

  user       = var.ci_user_name
  policy_arn = aws_iam_policy.ci_deploy.arn
}
