#!/usr/bin/env bash
set -euo pipefail

REGION=ap-southeast-2
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
ECR_URL="${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com"

REPO_NAME=skinlesion-lambda
VERSION=v1

REPO_URL="${ECR_URL}/${REPO_NAME}"
LOCAL_IMAGE="${REPO_NAME}:${VERSION}"
REMOTE_IMAGE_TAG="${REPO_URL}:${VERSION}"


aws ecr get-login-password \
  --region ${REGION} \
| docker login \
  --username AWS \
  --password-stdin ${ECR_URL}



docker build \
    --platform linux/amd64 \
    --provenance=false \
    -t "${LOCAL_IMAGE}" \
    -f Dockerfile.lambda .
docker tag ${LOCAL_IMAGE} ${REMOTE_IMAGE_TAG}
docker push ${REMOTE_IMAGE_TAG}

echo "Done"