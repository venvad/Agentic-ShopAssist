resource "aws_ecr_repository" "app" {
  for_each = toset(["api", "ui"])

  name                 = "shopassist-${each.key}"
  image_tag_mutability = "IMMUTABLE" # a tag is a git SHA and always names the same image
  force_delete         = true        # `terraform destroy` works with images inside

  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "app" {
  for_each = aws_ecr_repository.app

  repository = each.value.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the last 20 images"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 20
      }
      action = { type = "expire" }
    }]
  })
}

resource "aws_db_subnet_group" "main" {
  name       = "shopassist"
  subnet_ids = aws_subnet.private[*].id
}

# Every row can be rebuilt from the input files (docs/ops.md), so destroy takes no final
# snapshot and needs no deletion protection.
resource "aws_db_instance" "main" {
  identifier     = "shopassist"
  engine         = "postgres"
  engine_version = "16"
  instance_class = "db.t4g.micro"

  allocated_storage = 20
  storage_type      = "gp3"
  storage_encrypted = true

  db_name  = "shopassist"
  username = "shopassist_admin"
  # RDS keeps the admin password in its own Secrets Manager secret, never in Terraform state.
  manage_master_user_password = true

  db_subnet_group_name   = aws_db_subnet_group.main.name
  vpc_security_group_ids = [aws_security_group.db.id]
  publicly_accessible    = false

  backup_retention_period    = 7
  auto_minor_version_upgrade = true
  skip_final_snapshot        = true
  deletion_protection        = false
}

# Values are JSON objects set by hand (docs/ops.md), so they never enter Terraform state.
# ECS reads single keys from them. A recovery window of 0 lets `destroy` and a later `apply`
# reuse the names; the default would reserve them for up to 30 days.
resource "aws_secretsmanager_secret" "app" {
  name                    = "shopassist/app"
  description             = "API keys, auth secrets and DB__DSN for the API task"
  recovery_window_in_days = 0
}

resource "aws_secretsmanager_secret" "migrator" {
  name                    = "shopassist/migrator"
  description             = "DB__MIGRATOR_DSN for the migration task only"
  recovery_window_in_days = 0
}
