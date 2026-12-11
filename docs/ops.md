# Operations

Commands for deploying and operating shopassist on AWS (`infra/terraform/`; design rationale in [`decisions.md`](decisions.md#infrastructure--operations)).

Requires: AWS CLI v2 with the [Session Manager plugin](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html), admin AWS credentials, Terraform ≥ 1.10, Docker, `jq`, `gh`, a Route 53 hosted zone, and a Qdrant Cloud cluster. Run commands from the repository root.

```bash
export AWS_REGION=us-east-1
tf() { terraform -chdir=infra/terraform "$@"; }
```

## One-time setup

**1. State bucket.** Terraform locks S3 state with a native lock file (no DynamoDB). Outside `us-east-1`, add `--create-bucket-configuration LocationConstraint=$AWS_REGION`.

```bash
export STATE_BUCKET="shopassist-tfstate-$(aws sts get-caller-identity --query Account --output text)"
aws s3api create-bucket --bucket "$STATE_BUCKET" --region "$AWS_REGION"
aws s3api put-bucket-versioning --bucket "$STATE_BUCKET" --versioning-configuration Status=Enabled
aws s3api put-public-access-block --bucket "$STATE_BUCKET" --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
```

**2. First apply (`desired_count=0`).** Services stay stopped until the DB is seeded. Confirm the SNS alarm email after applying.

```bash
cp infra/terraform/terraform.tfvars.example infra/terraform/terraform.tfvars   # fill it in
tf init -backend-config="bucket=$STATE_BUCKET" -backend-config="region=$AWS_REGION"
tf plan -var desired_count=0 -out=tfplan
tf apply tfplan
```

If the account already has a GitHub OIDC provider, import it first:

```bash
tf import aws_iam_openid_connect_provider.github \
  "arn:aws:iam::$(aws sts get-caller-identity --query Account --output text):oidc-provider/token.actions.githubusercontent.com"
```

**3. Push `initial` images** (linux/amd64, even on Apple Silicon):

```bash
REGISTRY=$(tf output -json ecr_repository_urls | jq -r .api | cut -d/ -f1)
aws ecr get-login-password | docker login --username AWS --password-stdin "$REGISTRY"
for image in api ui; do
  docker build --platform linux/amd64 -f "docker/$image.Dockerfile" -t "$REGISTRY/shopassist-$image:initial" .
  docker push "$REGISTRY/shopassist-$image:initial"
done
```

**4. Secrets.** Generate the database passwords in this shell now, because step 6 reuses `$APP_DB_PASSWORD` and `$MIGRATOR_DB_PASSWORD`. RDS Postgres 16 requires TLS (`sslmode=require`). ECS fails to start if any referenced key is missing; `LANGSMITH_API_KEY` may be `""` (tracing stays off).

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

**5. Tunnel to private RDS** (run in a second terminal and leave open; also used for reindexing). It re-exports everything it needs because a new terminal has none of the variables above:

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

If `start-session` says the target isn't connected yet, wait 30 s and retry. The task auto-stops after an hour, or stop it manually with `aws ecs stop-task --cluster "$CLUSTER" --task "$TASK"`.

**6. Roles and schemas** (`migrations/bootstrap.sql`), through the tunnel, then replace the script's local passwords:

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

**7. Migrations, catalog, and stock**, through the tunnel. Export `LLM__FAKE=false` explicitly so a local `.env` with `LLM__FAKE=true` cannot write fake vectors to Qdrant Cloud.

```bash
DB__MIGRATOR_DSN="postgresql://migrator:$MIGRATOR_DB_PASSWORD@localhost:5433/shopassist?sslmode=require" \
  uv run alembic upgrade head

export DB__DSN="postgresql://app:$APP_DB_PASSWORD@localhost:5433/shopassist?sslmode=require"
export LLM__FAKE=false QDRANT__URL=... QDRANT__API_KEY=... OPENAI_API_KEY=...
uv run shopassist ingest --version 1
uv run shopassist seed-inventory
```

**8. Start the services** (restore `desired_count` to 1), verify readiness, then stop the tunnel task:

```bash
tf plan -out=tfplan && tf apply tfplan
curl --fail "$(tf output -raw app_url)/health/ready"
```

**9. GitHub `production` environment and CI settings** (the deploy role trusts only `production`; the smoke-test user registers on first sign-in):

```bash
gh api -X PUT "repos/{owner}/{repo}/environments/production"
gh variable set AWS_REGION --body "$AWS_REGION"
gh variable set AWS_DEPLOY_ROLE_ARN --body "$(tf output -raw github_deploy_role_arn)"
gh variable set APP_URL --body "$(tf output -raw app_url)"
gh secret set SMOKE_USERNAME --env production --body smoke-test
gh secret set SMOKE_PASSWORD --env production --body "$(openssl rand -hex 16)"
gh secret set ACCESS_CODE --env production   # paste AUTH__ACCESS_CODE
```

In the branch ruleset, require `lint`, `test`, `security`, `terraform`, and `evals-smoke` once each has run on a PR.

## Deploy

Merging to `main` triggers [`.github/workflows/deploy.yaml`](../.github/workflows/deploy.yaml); `gh workflow run deploy.yaml` runs it manually. It builds SHA-tagged images, runs `alembic upgrade head` as a gated one-off task, rolls out API then UI, and finishes with a `/health/ready` and live streamed-turn smoke test.

Migrations must stay backward compatible (expand, deploy, then contract in a later release) because old tasks continue running during rollout and on rollback.

## Rollback

Unhealthy rollouts roll back automatically via the ECS circuit breaker. To roll back manually (`shopassist-ui` works the same way):

```bash
aws ecs list-task-definitions --family-prefix shopassist-api --sort DESC --max-items 5
aws ecs update-service --cluster shopassist --service shopassist-api --task-definition shopassist-api:<revision>
```

If the bad revision was hand-registered with a changed command, env, or size, deregister it so the next CI deploy doesn't inherit it (CI copies the latest active revision and replaces only image + `APP_VERSION`):

```bash
aws ecs deregister-task-definition --task-definition shopassist-api:<bad revision>
```

## Reindex

Requires the RDS tunnel (step 5), the step 7 exports (including `LLM__FAKE=false`), and `COHERE_API_KEY` (for the retrieval eval's `hybrid_rerank` check):

```bash
export COHERE_API_KEY=...
uv run shopassist ingest --version 2 &&
uv run python -m evals.cli run --suite full --suite-filter retrieval --collection-version 2 &&
uv run shopassist alias --version 2
```

Use an unused version in all three commands, including after a failed build. Keep the previous version for rollback. If the prior version was 1, `uv run shopassist alias --version 1` restores both Qdrant aliases. Product metadata in Postgres stays current. Older versions lack a completion marker, so verify the target was previously serving traffic.

## Remove stock from unpriced products

Databases seeded before `seed-inventory` skipped unpriced products still hold stock for them, because seeding never deletes rows. Run this once, through the RDS tunnel (step 5) as the `app` user, or locally with `docker compose exec postgres psql -U app -d shopassist`. Reservations go first because they reference stock rows:

```sql
BEGIN;
DELETE FROM inventory.reservations r USING catalog.products p WHERE p.asin = r.asin AND p.price IS NULL;
DELETE FROM inventory.stock s USING catalog.products p WHERE p.asin = s.asin AND p.price IS NULL;
COMMIT;
```

## Rotate a secret

Tasks read secrets at startup, so update Secrets Manager and force a new deployment:

```bash
aws secretsmanager get-secret-value --secret-id shopassist/app --query SecretString --output text > app.json
# edit app.json
aws secretsmanager put-secret-value --secret-id shopassist/app --secret-string file://app.json && rm app.json
aws ecs update-service --cluster shopassist --service shopassist-api --force-new-deployment
```

- Rotating `AUTH__JWT_SECRET` signs every shopper out.
- For a database password, run `ALTER ROLE ... PASSWORD` through the tunnel before updating the DSN and redeploying (existing pooled connections stay valid in between).

## Logs

```bash
aws logs tail /ecs/shopassist-api --follow
```

CloudWatch Logs Insights queries on `/ecs/shopassist-api` (run one query at a time):

```text
# Errors and warnings
fields @timestamp, event, request_id, @message
| filter level in ["error", "warning"]
| sort @timestamp desc | limit 50

# Single request trace (request_id from X-Request-ID header)
fields @timestamp, event, @message | filter request_id = "<id>" | sort @timestamp asc

# Turn outcomes (EMF lines double as log events)
filter ispresent(outcome) | stats count(*) by outcome

# Turn latency percentiles
filter ispresent(`turn.duration_ms`) | stats pct(`turn.duration_ms`, 50), pct(`turn.duration_ms`, 95)
```

## Cost control

Roughly $115/month with 1 task per service (`us-east-1` list prices): NAT gateway ~$35, ALB ~$20, RDS ~$15, public IPv4s ~$11, Fargate API (0.5 vCPU / 2 GB) ~$21, UI ~$9. LLM spend is separate (`shopassist-llm-daily-cost` alarms above `daily_llm_budget_usd`).

```bash
tf apply -var desired_count=0           # pause Fargate; NAT, ALB and RDS still bill (~$80/month)

gh variable delete AWS_DEPLOY_ROLE_ARN  # deploy.yaml skips green instead of failing on merges
tf destroy                              # removes stack, ECR images, secrets (no recovery window) and logs
```

Only the S3 state bucket and Route 53 hosted zone (~$0.50/month) remain after `tf destroy`. Rebuild from step 2.
