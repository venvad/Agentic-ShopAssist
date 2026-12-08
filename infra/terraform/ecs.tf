locals {
  # Keys of the shopassist/app secret; each becomes an environment variable of the API.
  api_secret_keys = [
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "COHERE_API_KEY",
    "AUTH__JWT_SECRET",
    "AUTH__ACCESS_CODE",
    "DB__DSN",
    "QDRANT__API_KEY",
    "LANGSMITH_API_KEY",
  ]

  # Deploys replace the image and APP_VERSION; everything else here is the source of truth.
  api_image = "${aws_ecr_repository.app["api"].repository_url}:${var.image_tag}"
  ui_image  = "${aws_ecr_repository.app["ui"].repository_url}:${var.image_tag}"
}

resource "aws_ecs_cluster" "main" {
  name = "shopassist"
}

# Service Connect: the UI reaches the API at http://api:8000 inside the VPC, not through the ALB.
resource "aws_service_discovery_http_namespace" "main" {
  name = "shopassist"
}

resource "aws_cloudwatch_log_group" "app" {
  for_each = toset(["api", "ui", "migrate"])

  name              = "/ecs/shopassist-${each.key}"
  retention_in_days = 30
}

data "aws_iam_policy_document" "ecs_tasks_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
  }
}

# Used by ECS itself to pull images, write logs and read the secrets into the containers.
resource "aws_iam_role" "execution" {
  name               = "shopassist-ecs-execution"
  assume_role_policy = data.aws_iam_policy_document.ecs_tasks_assume.json
}

resource "aws_iam_role_policy_attachment" "execution" {
  role       = aws_iam_role.execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

data "aws_iam_policy_document" "read_secrets" {
  statement {
    actions   = ["secretsmanager:GetSecretValue"]
    resources = [aws_secretsmanager_secret.app.arn, aws_secretsmanager_secret.migrator.arn]
  }
}

resource "aws_iam_role_policy" "execution_secrets" {
  name   = "read-secrets"
  role   = aws_iam_role.execution.id
  policy = data.aws_iam_policy_document.read_secrets.json
}

# The API and UI call no AWS APIs, so they have no task role. The migration task has one only
# for ECS Exec, which docs/ops.md uses to tunnel from a laptop to the private database.
resource "aws_iam_role" "migrate_task" {
  name               = "shopassist-migrate-task"
  assume_role_policy = data.aws_iam_policy_document.ecs_tasks_assume.json
}

data "aws_iam_policy_document" "ecs_exec" {
  statement {
    actions = [
      "ssmmessages:CreateControlChannel",
      "ssmmessages:CreateDataChannel",
      "ssmmessages:OpenControlChannel",
      "ssmmessages:OpenDataChannel",
    ]
    resources = ["*"] # these actions don't support resource-level permissions
  }
}

resource "aws_iam_role_policy" "migrate_task_exec" {
  name   = "ecs-exec"
  role   = aws_iam_role.migrate_task.id
  policy = data.aws_iam_policy_document.ecs_exec.json
}

resource "aws_ecs_task_definition" "api" {
  family                   = "shopassist-api"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = var.api_cpu
  memory                   = var.api_memory
  execution_role_arn       = aws_iam_role.execution.arn

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = "X86_64"
  }

  container_definitions = jsonencode([{
    name      = "api"
    image     = local.api_image
    essential = true
    # No appProtocol: Service Connect then proxies plain TCP. In HTTP mode Envoy applies a
    # per-request timeout that would cut long SSE turns.
    portMappings = [{ name = "api", containerPort = 8000, protocol = "tcp" }]
    environment = [
      { name = "ENV", value = "prod" }, # also makes startup reject a weak AUTH__JWT_SECRET
      { name = "APP_VERSION", value = var.image_tag },
      { name = "LLM__FAKE", value = "false" },
      { name = "QDRANT__URL", value = var.qdrant_url },
      { name = "CORS__ALLOWED_ORIGINS", value = jsonencode(["https://${var.domain_name}"]) },
      { name = "LANGSMITH_TRACING", value = "true" },
    ]
    secrets = [for key in local.api_secret_keys : {
      name      = key
      valueFrom = "${aws_secretsmanager_secret.app.arn}:${key}::"
    }]
    # Longer than uvicorn's 65 s grace period, so a turn in progress finishes before SIGKILL.
    stopTimeout = 90
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.app["api"].name
        awslogs-region        = var.aws_region
        awslogs-stream-prefix = "api"
      }
    }
  }])
}

resource "aws_ecs_task_definition" "ui" {
  family                   = "shopassist-ui"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = var.ui_cpu
  memory                   = var.ui_memory
  execution_role_arn       = aws_iam_role.execution.arn

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = "X86_64"
  }

  container_definitions = jsonencode([{
    name         = "ui"
    image        = local.ui_image
    essential    = true
    portMappings = [{ name = "ui", containerPort = 8501, protocol = "tcp" }]
    environment = [
      { name = "APP_VERSION", value = var.image_tag },
      { name = "UI__API_BASE_URL", value = "http://api:8000" },
    ]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.app["ui"].name
        awslogs-region        = var.aws_region
        awslogs-stream-prefix = "ui"
      }
    }
  }])
}

# Runs `alembic upgrade head` from the API image before each rollout. It is the only task that
# holds the migrator's DSN, so the running API can't change table definitions.
resource "aws_ecs_task_definition" "migrate" {
  family                   = "shopassist-migrate"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 256
  memory                   = 512
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.migrate_task.arn

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = "X86_64"
  }

  container_definitions = jsonencode([{
    name      = "migrate"
    image     = local.api_image
    essential = true
    command   = ["alembic", "upgrade", "head"]
    environment = [
      { name = "APP_VERSION", value = var.image_tag },
    ]
    secrets = [{
      name      = "DB__MIGRATOR_DSN"
      valueFrom = "${aws_secretsmanager_secret.migrator.arn}:DB__MIGRATOR_DSN::"
    }]
    # Recommended for ECS Exec: reaps the processes an exec session leaves behind.
    linuxParameters = { initProcessEnabled = true }
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.app["migrate"].name
        awslogs-region        = var.aws_region
        awslogs-stream-prefix = "migrate"
      }
    }
  }])
}

resource "aws_ecs_service" "api" {
  name                              = "shopassist-api"
  cluster                           = aws_ecs_cluster.main.id
  task_definition                   = aws_ecs_task_definition.api.arn
  desired_count                     = var.desired_count
  launch_type                       = "FARGATE"
  health_check_grace_period_seconds = 60

  network_configuration {
    subnets         = aws_subnet.private[*].id
    security_groups = [aws_security_group.tasks.id]
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.api.arn
    container_name   = "api"
    container_port   = 8000
  }

  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  service_connect_configuration {
    enabled   = true
    namespace = aws_service_discovery_http_namespace.main.arn

    service {
      port_name = "api"

      client_alias {
        dns_name = "api"
        port     = 8000
      }
    }
  }

  # CI registers a new revision on every deploy; Terraform must not roll it back.
  lifecycle {
    ignore_changes = [task_definition]
  }

  depends_on = [aws_lb_listener.https]
}

resource "aws_ecs_service" "ui" {
  name                              = "shopassist-ui"
  cluster                           = aws_ecs_cluster.main.id
  task_definition                   = aws_ecs_task_definition.ui.arn
  desired_count                     = var.desired_count
  launch_type                       = "FARGATE"
  health_check_grace_period_seconds = 60

  network_configuration {
    subnets         = aws_subnet.private[*].id
    security_groups = [aws_security_group.tasks.id]
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.ui.arn
    container_name   = "ui"
    container_port   = 8501
  }

  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  # A client of the namespace only: it resolves `api`, and serves nothing through it.
  service_connect_configuration {
    enabled   = true
    namespace = aws_service_discovery_http_namespace.main.arn
  }

  lifecycle {
    ignore_changes = [task_definition]
  }

  # A Service Connect client learns only the services that exist when its deployment starts.
  # Created alongside the API, the UI couldn't resolve `api` until it was redeployed.
  depends_on = [aws_lb_listener.https, aws_ecs_service.api]
}
