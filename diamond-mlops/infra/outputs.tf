output "bucket_name" {
  description = "The project bucket."
  value       = aws_s3_bucket.data.bucket
}

output "dvc_remote_url" {
  description = "dvc remote add -d s3 <this>"
  value       = "s3://${aws_s3_bucket.data.bucket}/dvc"
}

output "mlflow_artifact_root" {
  description = "make mlflow MLFLOW_ARTIFACT_ROOT=<this>"
  value       = "s3://${aws_s3_bucket.data.bucket}/mlflow"
}

output "releases_url" {
  description = "Model exports for deploys: <this>/v<version>/model.json and model.joblib."
  value       = "s3://${aws_s3_bucket.data.bucket}/releases"
}

output "ecr_repository_url" {
  description = "The repository for scripts/push_ecr.sh and the ECR_REPOSITORY variable in GitHub."
  value       = aws_ecr_repository.api.repository_url
}

output "function_name" {
  description = "The Lambda function, once image_uri is set."
  value       = local.deploy_function ? aws_lambda_function.api[0].function_name : null
}

output "function_url" {
  description = "curl <this>health. Null until image_uri is set."
  value       = local.deploy_function ? aws_lambda_function_url.api[0].function_url : null
}

output "ci_deploy_policy_arn" {
  description = "Attach to the GitHub Actions IAM user, or set ci_user_name."
  value       = aws_iam_policy.ci_deploy.arn
}
