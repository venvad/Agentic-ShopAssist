# Operations

Commands for running shopassist on AWS. The stack is in `infra/terraform/`; the reasons behind it are in `docs/decisions.md` (M8).

Needs: an AWS account with admin credentials, the AWS CLI v2 with the [Session Manager plugin](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html), Terraform ≥ 1.10, Docker, `jq`, `gh`, a Route 53 hosted zone and a Qdrant Cloud cluster. Commands run from the repository root unless they `cd`.

```bash
export AWS_REGION=us-east-1
tf() { terraform -chdir=infra/terraform "$@"; }
```

## One-time setup

**1. State bucket.** Terraform keeps its state here and locks it with a lock file (no DynamoDB). Outside `us-east-1`, add `--create-bucket-configuration LocationConstraint=$AWS_REGION`.

```bash
export STATE_BUCKET="shopassist-tfstate-$(aws sts get-caller-identity --query Account --output text)"
aws s3api create-bucket --bucket "$STATE_BUCKET" --region "$AWS_REGION"
aws s3api put-bucket-versioning --bucket "$STATE_BUCKET" --versioning-configuration Status=Enabled
aws s3api put-public-access-block --bucket "$STATE_BUCKET" --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
```

**2. First apply, with no tasks running.** The database isn't set up yet, so the services start at 0. Then confirm the SNS email.

```bash
cp infra/terraform/terraform.tfvars.example infra/terraform/terraform.tfvars   # fill it in
tf init -backend-config="bucket=$STATE_BUCKET" -backend-config="region=$AWS_REGION"
tf plan -var desired_count=0 -out=tfplan
tf apply tfplan
```

If the account already has a GitHub OIDC provider, import it before applying:

```bash
tf import aws_iam_openid_connect_provider.github \
  "arn:aws:iam::$(aws sts get-caller-identity --query Account --output text):oidc-provider/token.actions.githubusercontent.com"
```

**3. First images**, tagged `initial` (the tag the task definitions start with). The tasks are x86_64, so build for that platform even on an Apple Silicon Mac.

```bash
REGISTRY=$(tf output -json ecr_repository_urls | jq -r .api | cut -d/ -f1)
aws ecr get-login-password | docker login --username AWS --password-stdin "$REGISTRY"
for image in api ui; do
  docker build --platform linux/amd64 -f "docker/$image.Dockerfile" -t "$REGISTRY/shopassist-$image:initial" .
  docker push "$REGISTRY/shopassist-$image:initial"
done
```

**4. Secrets.** Pick the database passwords now: the DSNs need them, and the roles get them in step 6. RDS Postgres 16 accepts only TLS connections, hence `sslmode=require`. ECS won't start a task whose secret key is missing, so every key must exist; `LANGSMITH_API_KEY` may be empty (tracing then stays off).

```bash
DB=$(tf output -raw db_address)
APP_DB_PASSWORD=$(openssl rand -hex 24)
MIGRATOR_DB_PASSWORD=$(openssl rand -hex 24)

jq -n --arg db "$DB" --arg pw "$MIGRATOR_DB_PASSWORD" \
  '{DB__MIGRATOR_DSN: "postgresql://migrator:\($pw)@\($db):5432/shopassist?sslmode=require"}' > migrator.json

jq -n --arg db "$DB" --arg pw "$APP_DB_PASSWORD" --arg jwt "$(openssl rand -hex 32)" '{
  OPENAI_API_KEY: "", ANTHROPIC_API_KEY: "", COHERE_API_KEY: "", QDRANT__API_KEY: "",
  LANGSMITH_API_KEY: "", AUTH__ACCESS_CODE: "", AUTH__JWT_SECRET: $jwt,
  DB__DSN: "postgresql://app:\($pw)@\($db):5432/shopassist?sslmode=require"}' > app.json
# fill in the empty values in app.json, then:

aws secretsmanager put-secret-value --secret-id shopassist/migrator --secret-string file://migrator.json
aws secretsmanager put-secret-value --secret-id shopassist/app --secret-string file://app.json
rm migrator.json app.json
```

**5. Tunnel to the database.** RDS is private. A one-off migration task that sleeps, opened with ECS Exec, forwards `localhost:5433` to it, with no bastion host and no public database. Run this in a new terminal and leave it open; it is also how reindexing reaches the database. It sets everything it needs, because a new terminal has none of the variables above.

```bash
export AWS_REGION=us-east-1
CLUSTER=shopassist
DB=$(terraform -chdir=infra/terraform output -raw db_address)
TASK=$(aws ecs run-task --cluster "$CLUSTER" --task-definition shopassist-migrate \
  --launch-type FARGATE --enable-execute-command \
  --network-configuration "$(terraform -chdir=infra/terraform output -raw task_network_configuration)" \
  --overrides '{"containerOverrides": [{"name": "migrate", "command": ["sleep", "3600"]}]}' \
  --query 'tasks[0].taskArn' --output text)
aws ecs wait tasks-running --cluster "$CLUSTER" --tasks "$TASK"
RUNTIME=$(aws ecs describe-tasks --cluster "$CLUSTER" --tasks "$TASK" \
  --query 'tasks[0].containers[0].runtimeId' --output text)
aws ssm start-session --target "ecs:${CLUSTER}_${TASK##*/}_${RUNTIME}" \
  --document-name AWS-StartPortForwardingSessionToRemoteHost \
  --parameters "{\"host\": [\"$DB\"], \"portNumber\": [\"5432\"], \"localPortNumber\": [\"5433\"]}"
```

If `start-session` says the target isn't connected, the exec agent is still starting: wait 30 seconds and retry. The task stops itself after an hour, or: `aws ecs stop-task --cluster "$CLUSTER" --task "$TASK"`.

**6. Roles and schemas** (`migrations/bootstrap.sql`), as the RDS admin, through the tunnel. The script grants the admin both roles, since RDS's admin isn't a true superuser. Then the roles get the real passwords in place of the script's local ones.

```bash
export PGPASSWORD=$(aws secretsmanager get-secret-value --secret-id "$(tf output -raw db_admin_secret_arn)" \
  --query SecretString --output text | jq -r .password)
psql_admin() {
  docker run --rm -i -e PGPASSWORD postgres:16-alpine psql -v ON_ERROR_STOP=1 \
    "host=host.docker.internal port=5433 dbname=shopassist user=shopassist_admin sslmode=require" "$@"
}
psql_admin < migrations/bootstrap.sql
psql_admin -c "ALTER ROLE app PASSWORD '$APP_DB_PASSWORD'" \
  -c "ALTER ROLE migrator PASSWORD '$MIGRATOR_DB_PASSWORD'"
unset PGPASSWORD
```

**7. Schema, catalog and stock**, through the tunnel. `ingest` needs the data files (`DATA__PRODUCTS_PATH`, `DATA__REVIEWS_PATH`) and writes vectors straight to Qdrant Cloud. Exported variables override `.env`, and `LLM__FAKE=false` matters most: a local `.env` with `LLM__FAKE=true` would write fake vectors into the production index without any error.

```bash
DB__MIGRATOR_DSN="postgresql://migrator:$MIGRATOR_DB_PASSWORD@localhost:5433/shopassist?sslmode=require" \
  uv run alembic upgrade head

export DB__DSN="postgresql://app:$APP_DB_PASSWORD@localhost:5433/shopassist?sslmode=require"
export LLM__FAKE=false QDRANT__URL=...  QDRANT__API_KEY=...  OPENAI_API_KEY=...
uv run shopassist ingest --version 1
uv run shopassist seed-inventory
```

**8. Start the services** (`desired_count` back to its default of 1, or set it in `terraform.tfvars`), then stop the tunnel task.

```bash
tf plan -out=tfplan && tf apply tfplan
curl --fail "$(tf output -raw app_url)/health/ready"
```

**9. GitHub.** Create the `production` environment, which is the only one the deploy role trusts, plus the variables and smoke-test secrets `deploy.yaml` reads. The smoke-test user is registered on its first sign-in.

```bash
gh api -X PUT "repos/{owner}/{repo}/environments/production"
gh variable set AWS_REGION --body "$AWS_REGION"
gh variable set AWS_DEPLOY_ROLE_ARN --body "$(tf output -raw github_deploy_role_arn)"
gh variable set APP_URL --body "$(tf output -raw app_url)"
gh secret set SMOKE_USERNAME --env production --body smoke-test
gh secret set SMOKE_PASSWORD --env production --body "$(openssl rand -hex 16)"
gh secret set ACCESS_CODE --env production   # paste AUTH__ACCESS_CODE
```

In the repository's branch ruleset, require `lint`, `test`, `security` and `terraform` (and `evals-smoke`), once each has run on a pull request.

## Deploy

Merging to `main` runs `.github/workflows/deploy.yaml`; `gh workflow run deploy.yaml` runs it by hand. It builds both images tagged with the commit SHA, runs `alembic upgrade head` as a one-off task and stops if it fails, rolls out the API and then the UI, and finishes with a smoke test: `/health/ready` and one streamed turn.

Migrations must stay backward compatible (expand, deploy, then contract in a later release): the old tasks keep running on the new schema until the rollout finishes, and a rollback runs the old image on it.

## Rollback

A rollout whose tasks don't become healthy is rolled back automatically by the ECS deployment circuit breaker. To go back to an earlier release by hand:

```bash
aws ecs list-task-definitions --family-prefix shopassist-api --sort DESC --max-items 5
aws ecs update-service --cluster shopassist --service shopassist-api --task-definition shopassist-api:<revision>
```

The UI rolls back the same way (`shopassist-ui`).

Then deregister the bad revision if it was registered by hand (a changed command, environment or size). A deploy copies the family's latest active revision and replaces only the image and `APP_VERSION`, so a bad revision left active is copied into the next release. A revision that CI registered differs only in its image, which the next deploy replaces anyway.

```bash
aws ecs deregister-task-definition --task-definition shopassist-api:<bad revision>
```

## Reindex

Ingest a new collection version, check its retrieval quality, then point the aliases at it. `ingest` also upserts `catalog.products`, so it needs the tunnel (step 5) and the exports from step 7, `LLM__FAKE=false` included.

```bash
uv run shopassist ingest --version 2
uv run python -m evals.cli run --suite full --suite-filter retrieval --collection-version 2
uv run shopassist alias --version 2
```

## Rotate a secret

Tasks read their secrets when they start, so change the value, then replace the tasks.

```bash
aws secretsmanager get-secret-value --secret-id shopassist/app --query SecretString --output text > app.json
# edit app.json
aws secretsmanager put-secret-value --secret-id shopassist/app --secret-string file://app.json && rm app.json
aws ecs update-service --cluster shopassist --service shopassist-api --force-new-deployment
```

- A new `AUTH__JWT_SECRET` signs every shopper out.
- For a database password, run `ALTER ROLE ... PASSWORD` through the tunnel first, then update the DSN and redeploy. Connections the running tasks already hold stay open in between.

## Logs

```bash
aws logs tail /ecs/shopassist-api --follow
```

CloudWatch Logs Insights queries on `/ecs/shopassist-api`:

```text
# Errors and warnings
fields @timestamp, event, request_id, @message
| filter level in ["error", "warning"]
| sort @timestamp desc | limit 50

# Everything one request logged (request_id comes from the X-Request-ID response header)
fields @timestamp, event, @message | filter request_id = "<id>" | sort @timestamp asc

# Turn outcomes and latency over the last period (EMF lines double as log events)
filter ispresent(outcome) | stats count(*) by outcome
filter ispresent(`turn.duration_ms`) | stats pct(`turn.duration_ms`, 50), pct(`turn.duration_ms`, 95)
```

## Cost control

Roughly $115 a month with one task per service (us-east-1 list prices). Most of it is fixed: NAT gateway about $35, ALB about $20, RDS about $15, public IPv4 addresses about $11. Fargate adds about $21 for the API task (0.5 vCPU, 2 GB) and $9 for the UI. LLM usage is separate; the `shopassist-llm-daily-cost` alarm fires above `daily_llm_budget_usd`.

```bash
tf apply -var desired_count=0   # pause: stops Fargate charges; NAT, ALB and RDS still bill (~$80/month)

gh variable delete AWS_DEPLOY_ROLE_ARN   # deploy.yaml then skips instead of failing on merges
tf destroy                      # everything except the state bucket; steps 2–9 rebuild it
```

After `destroy`, a new `apply` starts again from step 2, and step 9 sets `AWS_DEPLOY_ROLE_ARN` again. The secrets are deleted immediately (no recovery window), so their names can be reused. Left behind: the state bucket and the Route 53 hosted zone (about $0.50 a month, plus the domain's renewal). The ECR images and the CloudWatch logs are deleted with the stack.
