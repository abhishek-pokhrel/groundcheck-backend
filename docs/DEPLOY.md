# Deploying the backend to AWS Lambda

One-time setup (about 20 minutes), then every merge to `main` deploys by itself
(`.github/workflows/deploy.yml`). Replace the values in `<angle brackets>`.

```bash
export AWS_REGION=us-east-2             # see "Region is not a free choice" below
export ACCOUNT=817246596436
export REPO=groundcheck-api
export FN=groundcheck-api
```

## Region is not a free choice

This AWS account sits in an Organization whose service control policies allow ECR and
Lambda in **us-east-2 only**. Every other region we tried returns:

```
AccessDeniedException ... with an explicit deny in a service control policy:
arn:aws:organizations::432039286318:policy/o-9l9bf85n32/service_control_policy/p-sjce4gyo
```

The deny applies to every principal in the account, including roles with
`AdministratorAccess`, because an SCP sits above IAM. Confirmed denied: us-east-1,
ca-central-1, us-west-2, eu-west-1, ap-northeast-1, ap-northeast-2. If a command fails
with that error, check `$AWS_REGION` before anything else.

## 1. ECR repository (keeps the last 3 images)

```bash
aws ecr create-repository --repository-name $REPO --region $AWS_REGION
aws ecr put-lifecycle-policy --repository-name $REPO --region $AWS_REGION --lifecycle-policy-text '{
  "rules":[{"rulePriority":1,"description":"keep last 3","selection":{"tagStatus":"any",
  "countType":"imageCountMoreThan","countNumber":3},"action":{"type":"expire"}}]}'
```

## 2. First image (Lambda needs an image before the function can exist)

Build for x86_64 (the Lambda architecture), even on an Apple Silicon Mac:

```bash
aws ecr get-login-password --region $AWS_REGION | \
  docker login --username AWS --password-stdin $ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com
docker build --provenance=false --platform linux/amd64 -t groundcheck-api .
docker tag groundcheck-api ${ACCOUNT}.dkr.ecr.${AWS_REGION}.amazonaws.com/${REPO}:latest
docker push ${ACCOUNT}.dkr.ecr.${AWS_REGION}.amazonaws.com/${REPO}:latest
```

Keep the braces around `${REPO}`. In zsh, `$REPO:latest` is read as the `:l` lowercase
modifier followed by `atest`, so the image gets tagged `groundcheck-apiatest` and the push
creates a repository nobody is looking at.

(The emulated amd64 build is slow on a Mac, 10+ minutes the first time. That is normal.)

## 3. Lambda function

```bash
aws iam create-role --role-name $FN-exec --assume-role-policy-document '{
  "Version":"2012-10-17","Statement":[{"Effect":"Allow",
  "Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam attach-role-policy --role-name $FN-exec \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole

aws lambda create-function --function-name $FN --package-type Image \
  --code ImageUri=$ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com/$REPO:latest \
  --role arn:aws:iam::$ACCOUNT:role/$FN-exec \
  --architectures x86_64 --memory-size 3008 --timeout 60 --region $AWS_REGION
```

Settings that matter: **x86_64, 3008 MB, 120 s timeout**.

Measured on this function: **0.85 s warm, 29 s cold**, and the very first invocation after a
new image is pushed took over 60 s because the worker also pulls the 1.2 GB image. Lambda
caches that image per worker, but a brand new worker pays it again, so 60 s will time out
occasionally. 120 s absorbs it; warm latency is unaffected because Lambda bills actual
duration, not the limit.

`INIT_REPORT ... Phase: init Status: timeout` in the logs is expected and harmless. Lambda
caps the init phase at 10 s; loading two models exceeds that, so it re-runs initialisation
inside the invocation, where it has the full function timeout.

## 4. Environment variables (set on Lambda, never in the image)

Use the **transaction pooler** string for `DATABASE_URL` (port 6543). The code strips
`?pgbouncer=true` itself.

```bash
aws lambda update-function-configuration --function-name $FN --region $AWS_REGION \
  --environment 'Variables={DATABASE_URL=<pooler url>,SUPABASE_URL=https://<ref>.supabase.co,ALLOWED_ORIGINS=http://localhost:5173\,https://<vercel-app>.vercel.app}'
```

Keep the `\,` escapes. `ALLOWED_ORIGINS` holds several URLs, and an unescaped comma makes
the CLI split the value into separate environment variables, so the app silently sees only
the first origin and browsers get a CORS failure that looks like a code bug.

(`TOP_K`, thresholds and model names have defaults. Add `SUPABASE_JWT_SECRET` only if the
project still uses the legacy HS256 secret.)

## 5. Function URL (auth NONE: the app verifies the Supabase JWT itself)

Do **not** enable CORS on the Function URL. FastAPI sends the CORS headers, and doubled headers
break browsers.

```bash
aws lambda create-function-url-config --function-name $FN --auth-type NONE --region $AWS_REGION

# BOTH statements are required, and they take different flags
aws lambda add-permission --function-name $FN --statement-id public-url \
  --action lambda:InvokeFunctionUrl --principal "*" --function-url-auth-type NONE --region $AWS_REGION
aws lambda add-permission --function-name $FN --statement-id public-url-invoke \
  --action lambda:InvokeFunction --principal "*" --region $AWS_REGION

aws lambda get-function-url-config --function-name $FN --query FunctionUrl --output text
```

With only the first statement the URL answers **403**: *"Invoking a Function URL requires both
the lambda:InvokeFunctionUrl and lambda:InvokeFunction permissions."* Note that
`--function-url-auth-type` must be omitted from the second call; passing it fails with
*"FunctionUrlAuthType is only supported for lambda:InvokeFunctionUrl action"*.

That URL is the frontend's `VITE_API_BASE_URL` (the API lives under `/v1`).
Check it: `curl <url>v1/health` (the first call after idle loads the models, 5-30 s).

## 6. GitHub Actions to AWS (OIDC, no stored keys)

```bash
aws iam create-open-id-connect-provider --url https://token.actions.githubusercontent.com \
  --client-id-list sts.amazonaws.com
```

Create a role `groundcheck-deploy` trusted by that provider and restricted to this repository:

```json
{ "Version": "2012-10-17", "Statement": [{
  "Effect": "Allow",
  "Principal": {"Federated": "arn:aws:iam::<ACCOUNT>:oidc-provider/token.actions.githubusercontent.com"},
  "Action": "sts:AssumeRoleWithWebIdentity",
  "Condition": {
    "StringEquals": {"token.actions.githubusercontent.com:aud": "sts.amazonaws.com"},
    "StringLike": {"token.actions.githubusercontent.com:sub": "repo:abhishek-pokhrel/groundcheck-backend:ref:refs/heads/main"}
  }}]}
```

Give it a policy allowing `ecr:GetAuthorizationToken` (resource `*`), the ECR push actions
(`BatchCheckLayerAvailability`, `InitiateLayerUpload`, `UploadLayerPart`, `CompleteLayerUpload`,
`PutImage`, `BatchGetImage`, `GetDownloadUrlForLayer`) on the repository, and
`lambda:UpdateFunctionCode`, `lambda:GetFunction`, `lambda:GetFunctionConfiguration`,
`lambda:GetFunctionUrlConfig` on the function.

Then in GitHub: repo **Settings, Secrets and variables, Actions, Variables**:

| Variable | Value |
|---|---|
| `AWS_ROLE_ARN` | ARN of `groundcheck-deploy` |
| `AWS_REGION` | `us-east-2` (the only allowed region) |
| `ECR_REPOSITORY` | `groundcheck-api` |
| `LAMBDA_FUNCTION_NAME` | `groundcheck-api` |

From now on every push to `main` builds, pushes and updates the function, then calls `/v1/health`.

## 7. Supabase and frontend

- Add the Vercel URL to `ALLOWED_ORIGINS` (step 4) and to Supabase Auth redirect URLs.
- Frontend env: `VITE_API_BASE_URL=<Function URL without the trailing slash>`.

## Local checks

```bash
docker build --provenance=false -t groundcheck-api .
docker run -p 9100:8080 --env-file .env groundcheck-api
# Lambda emulator: POST a Function URL event to http://localhost:9100/2015-03-31/functions/function/invocations
```

Notes: warm requests reuse the loaded models; the first request after idle pays the model load
(~4 s measured locally, more on a cold Lambda). `/v1/health` doubles as a warm-up ping. Lambda
caps request bodies at 6 MB, which is why uploads are limited to 5 MB.
