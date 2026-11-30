output "image" {
  description = "The image every job definition runs"
  value       = local.image
}

output "job_definitions" {
  description = "Names to pass to `jobs.py submit`, or to submit by hand"
  value       = local.job_definitions
}

output "tmv_job_definition" {
  description = "The definition `jobs.py tmv_submit` submits ten-minute-version's steps to"
  value       = module.tmv.name
}

output "launcher_job_definition" {
  description = "The definition the schedules submit"
  value       = module.launcher.name
}

output "job_role_arn" {
  value = aws_iam_role.job.arn
}

# ------------------------------------------------------------------------------
# CI
# ------------------------------------------------------------------------------
# Set these as repository *variables* (not secrets -- a role ARN isn't one, and
# the workflow checks them against '' to stay dormant until they're wired up):
#   gh variable set AWS_PLAN_ROLE_ARN  --body "$(terraform output -raw ci_plan_role_arn)"
#   gh variable set AWS_APPLY_ROLE_ARN --body "$(terraform output -raw ci_apply_role_arn)"
#   gh variable set AWS_IMAGE_ROLE_ARN --body "$(terraform output -raw ci_image_role_arn)"

output "ci_plan_role_arn" {
  description = "role-to-assume for plan jobs (any branch, any PR)"
  value       = aws_iam_role.ci_plan.arn
}

output "ci_apply_role_arn" {
  description = "role-to-assume for apply jobs (main only)"
  value       = aws_iam_role.ci_apply.arn
}

output "ci_image_role_arn" {
  description = "role-to-assume for the image push (main only)"
  value       = aws_iam_role.ci_image.arn
}

output "picks_topic_arn" {
  description = "The SNS topic the picks job emails through; subscribe an address to it by hand."
  value       = aws_sns_topic.picks.arn
}
