# Stage 10: `terraform test` runs this configuration against a mocked AWS provider.
# No credentials, no AWS calls, no cost: even `apply` here only fills in invented values.
# `make tf-check` runs it. A real `plan` and `apply` against your account are manual steps.

mock_provider "aws" {
  override_data {
    target          = data.aws_caller_identity.current
    override_during = plan
    values = {
      account_id = "123456789012"
    }
  }

  # Invented values must still look like ARNs, because the provider checks their shape.
  mock_resource "aws_iam_role" {
    defaults = {
      arn = "arn:aws:iam::123456789012:role/diamond-api-lambda"
    }
  }

  mock_resource "aws_iam_policy" {
    defaults = {
      arn = "arn:aws:iam::123456789012:policy/diamond-ci-deploy"
    }
  }

  mock_resource "aws_cloudwatch_log_group" {
    defaults = {
      arn = "arn:aws:logs:us-east-1:123456789012:log-group:/aws/lambda/diamond-api"
    }
  }
}

# The baseline for every run, set here so a local terraform.tfvars (your image_uri and
# ci_user_name) cannot change what the tests assert.
variables {
  region                 = "us-east-1"
  bucket_name            = ""
  image_uri              = ""
  function_url_auth_type = "NONE"
  ci_user_name           = ""
}

run "first_apply_has_no_function" {
  # apply: the logs policy names the log group's ARN, which exists only after apply.
  command = apply

  assert {
    condition     = length(aws_lambda_function.api) == 0 && length(aws_lambda_function_url.api) == 0
    error_message = "Without image_uri there must be no function and no URL."
  }

  assert {
    condition     = aws_s3_bucket.data.bucket == "diamond-mlops-123456789012-us-east-1"
    error_message = "The default bucket name must include the account and region."
  }

  assert {
    condition     = aws_s3_bucket.data.force_destroy && aws_ecr_repository.api.force_delete
    error_message = "destroy must remove the bucket contents and the images."
  }

  assert {
    condition = alltrue([
      aws_s3_bucket_public_access_block.data.block_public_acls,
      aws_s3_bucket_public_access_block.data.block_public_policy,
      aws_s3_bucket_public_access_block.data.ignore_public_acls,
      aws_s3_bucket_public_access_block.data.restrict_public_buckets,
    ])
    error_message = "The bucket must block all public access."
  }

  assert {
    condition     = aws_cloudwatch_log_group.api.retention_in_days == 7
    error_message = "Logs must expire after 7 days by default."
  }

  assert {
    condition     = jsondecode(aws_iam_role_policy.lambda_logs.policy).Statement[0].Action == ["logs:CreateLogStream", "logs:PutLogEvents"]
    error_message = "The function role may only write logs."
  }

  assert {
    condition     = length(aws_iam_user_policy_attachment.ci_deploy) == 0
    error_message = "With no ci_user_name the deploy policy is attached to nobody."
  }
}

run "second_apply_deploys_the_image" {
  command = apply

  variables {
    image_uri    = "123456789012.dkr.ecr.us-east-1.amazonaws.com/diamond-api@sha256:0000000000000000000000000000000000000000000000000000000000000000"
    ci_user_name = "diamond-ci"
  }

  assert {
    condition     = aws_lambda_function.api[0].package_type == "Image" && aws_lambda_function.api[0].architectures == tolist(["x86_64"])
    error_message = "The function must run the x86_64 container image."
  }

  assert {
    condition     = aws_lambda_function.api[0].image_config[0].entry_point == tolist(["/opt/venv/bin/python", "-m", "awslambdaric"])
    error_message = "Lambda must start the runtime interface client from the image's virtual environment."
  }

  assert {
    condition     = aws_lambda_function.api[0].image_config[0].command == tolist(["api.lambda_handler.handler"])
    error_message = "The handler must be api/lambda_handler.py."
  }

  assert {
    condition     = aws_lambda_function.api[0].environment[0].variables["DIAMOND_MODEL_BUNDLE"] == "/models/champion"
    error_message = "The function must load the export inside the release image."
  }

  assert {
    condition     = aws_lambda_function_url.api[0].authorization_type == "NONE"
    error_message = "The default is a public URL for the test window."
  }

  assert {
    condition     = aws_iam_user_policy_attachment.ci_deploy[0].user == "diamond-ci"
    error_message = "The deploy policy must attach to the named CI user."
  }
}

run "signed_requests_only" {
  command = plan

  variables {
    image_uri              = "123456789012.dkr.ecr.us-east-1.amazonaws.com/diamond-api:abc123"
    function_url_auth_type = "AWS_IAM"
  }

  assert {
    condition     = aws_lambda_function_url.api[0].authorization_type == "AWS_IAM"
    error_message = "AWS_IAM must reach the function URL."
  }
}

run "rejects_an_unknown_auth_type" {
  command = plan

  variables {
    function_url_auth_type = "PUBLIC"
  }

  expect_failures = [var.function_url_auth_type]
}

run "rejects_an_image_outside_ecr" {
  command = plan

  variables {
    image_uri = "docker.io/library/python:latest"
  }

  expect_failures = [var.image_uri]
}
