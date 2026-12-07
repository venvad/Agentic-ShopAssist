output "app_url" {
  description = "Where the app is served; the deploy workflow's APP_URL variable."
  value       = "https://${var.domain_name}"
}

output "github_deploy_role_arn" {
  description = "The deploy workflow's AWS_DEPLOY_ROLE_ARN variable."
  value       = aws_iam_role.github_deploy.arn
}

output "ecr_repository_urls" {
  description = "Image repositories, by image."
  value       = { for name, repository in aws_ecr_repository.app : name => repository.repository_url }
}

output "cluster_name" {
  description = "ECS cluster that runs the services and one-off tasks."
  value       = aws_ecs_cluster.main.name
}

output "db_address" {
  description = "RDS hostname, for the DSNs in the secrets and the tunnel."
  value       = aws_db_instance.main.address
}

output "db_admin_secret_arn" {
  description = "Secret holding the RDS admin password (managed by RDS)."
  value       = aws_db_instance.main.master_user_secret[0].secret_arn
}

output "app_secret_arn" {
  description = "Secret the API reads its keys from."
  value       = aws_secretsmanager_secret.app.arn
}

output "migrator_secret_arn" {
  description = "Secret the migration task reads DB__MIGRATOR_DSN from."
  value       = aws_secretsmanager_secret.migrator.arn
}

output "task_network_configuration" {
  description = "Argument for `aws ecs run-task --network-configuration` (docs/ops.md)."
  value = jsonencode({
    awsvpcConfiguration = {
      subnets        = aws_subnet.private[*].id
      securityGroups = [aws_security_group.tasks.id]
      assignPublicIp = "DISABLED"
    }
  })
}
