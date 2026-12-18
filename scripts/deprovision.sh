#!/usr/bin/env bash
# Delete every billable AWS resource this project creates (SageMaker endpoints,
# endpoint configs, models, notebook instances, CloudFormation stacks, S3 artifacts).
#
# Status: stub. The real teardown arrives with the deploy step (`rl-inventory teardown`).
# Until then this script only prints the manual clean-up commands and exits 2.
set -euo pipefail

region="${AWS_REGION:-${AWS_DEFAULT_REGION:-us-east-1}}"

cat >&2 <<EOF
deprovision.sh is not implemented yet. Clean up by hand in region ${region}:

  aws sagemaker list-endpoints --region ${region}
  aws sagemaker delete-endpoint --endpoint-name <name> --region ${region}
  aws sagemaker list-endpoint-configs --region ${region}
  aws sagemaker delete-endpoint-config --endpoint-config-name <name> --region ${region}
  aws sagemaker list-notebook-instances --region ${region}
  aws sagemaker stop-notebook-instance --notebook-instance-name <name> --region ${region}
  aws cloudformation list-stacks --stack-status-filter CREATE_COMPLETE --region ${region}

Endpoints bill every hour they exist, even when idle.
EOF
exit 2
