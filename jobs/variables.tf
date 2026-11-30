variable "aws_region" {
  description = "AWS region to deploy into"
  type        = string
  default     = "us-east-2"
}

variable "image_tag" {
  description = "Image tag to run. CI tags every build `sha-<short commit sha>`; pin one here to make a run reproducible. The prefix is what the repository's lifecycle policy matches on, so a tag without it is kept indefinitely -- which is the right default for one a human made and the wrong one for a build."
  type        = string
  default     = "latest"
}

variable "artifacts_bucket" {
  description = "Bucket the published ModelRelease artifacts go to, which the webapp serves from. Not the batch bucket."
  type        = string
  default     = "invisible-string-artifacts-080353813015"
}

variable "optimize_schedule" {
  description = "When to run the full DAG. Optimization is the expensive stage -- a config with n_iter in the hundreds replays every season once per probe -- so it runs weekly rather than nightly."
  type        = string
  default     = "cron(0 3 ? * MON *)"
}

variable "publish_schedule" {
  description = "When to re-publish without re-optimizing. Daily, so ratings pick up new games against the existing fitted parameters."
  type        = string
  default     = "cron(0 9 * * ? *)"
}

variable "player_ratings_early_schedule" {
  description = "When the basketball player ratings run on their own, ahead of the daily publish: after EndGame's 4:30 basketball pulls, so the picks job can bet a game once its teams' last games are in. An EventBridge Scheduler cron expression in schedule_timezone."
  type        = string
  default     = "cron(0 5 * 11,12,1,2,3,4 ? *)"
}

variable "schedule_timezone" {
  description = "Timezone both schedules are evaluated in"
  type        = string
  default     = "America/Chicago"
}

variable "optimize_timeout_seconds" {
  description = "Per-attempt wall clock for one model's search. Also handed to the search as CASSANDRA_ATTEMPT_TIMEOUT_SECONDS, and a search stops itself ten minutes short of it with the best fit so far rather than be killed: a killed child fails the array and every evaluate and publish behind it."
  type        = number
  default     = 21600
}

variable "optimize_memory" {
  description = "MiB for an optimize child. The league's seasons are held for the whole search, but the GP's observations are what actually grow: measured peak is ~950 MiB for ncaafb glicko_compound at its 1000 iterations and ~1400 for nfl glicko_full at its 2720, where the fit alone peaks at 1345. 2048 is the largest value that still provably fits two children on one 2-vCPU instance -- a single 4096 child places today, so 2*2048 does -- and it leaves ~45% over the worst config checked in. Raising n_iter past ~2700 on any config means re-measuring this. See `vcpu` on the module in main.tf."
  type        = number
  default     = 2048
}

variable "game_control_memory" {
  description = "MiB for a game_control child. Holds a few weeks of decoded play-by-play at once, plus the league's seasons."
  type        = number
  default     = 4096
}

variable "epa_memory" {
  description = "MiB for an epa child. Same shape of work as game_control -- a few weeks of decoded play-by-play at once -- but it holds every regulation snap's EPA for a week rather than one float per game, so it gets its own knob rather than sharing that one."
  type        = number
  default     = 6144
}

variable "player_ratings_memory" {
  description = "MiB for a player-ratings child. A season's possession rows and their sparse design for one ten-minute-version fit, plus the season's plays and summaries on disk. A whole womens chain run, every season, peaked near 3 GB locally; one season's fit is less."
  type        = number
  default     = 6144
}

variable "tmv_memory" {
  description = "MiB for a ten-minute-version job (`cassandra-tmv`). The heaviest is a mens team-ratings backfill, ~9 GB virtual and 7.5 GB resident at its peak on a laptop; a chain test is 4-7 GB. 14336 places on an m*.xlarge."
  type        = number
  default     = 14336
}

variable "tmv_timeout_seconds" {
  description = "Per-attempt limit for a ten-minute-version job. A mens backfill ran ~3.5 hours on a laptop sharing its cores; 8 hours leaves room for a slower instance without letting a hung one run all day."
  type        = number
  default     = 28800
}

variable "qb_out_memory" {
  description = "MiB for a qb-out child. It reads the same weekly play-by-play the other two sweeps do, but keeps only a starter's name and a set of ball-carriers per team per game, so it needs far less than either -- the parquet for one week is the high-water mark, not anything it accumulates."
  type        = number
  default     = 4096
}

variable "publish_memory" {
  description = "MiB for a publish child. Higher than optimize: publish holds a league's seasons and the odds database at once."
  type        = number
  default     = 6144
}

variable "shared_outputs_parameter" {
  description = "SSM parameter aws-batch-optimization publishes its outputs to, read for the queue and the shared roles"
  type        = string
  default     = "/batch/shared-outputs"
}

# NB: there is deliberately no variable for the shared modules' git ref.
# Terraform requires `source` to be a literal -- it resolves modules before
# variables exist -- so pinning the shared modules means editing the `?ref=`
# in main.tf.

# ------------------------------------------------------------------------------
# CI
# ------------------------------------------------------------------------------

variable "github_repository" {
  description = "owner/repo allowed to assume the CI roles"
  type        = string
  default     = "NathanDeMaria/cassandra"
}

variable "github_owner_id" {
  description = <<-EOT
    Numeric ID of the GitHub account owning the repository.

    GitHub issues OIDC subjects in an immutable, ID-qualified form --
    `repo:OWNER@OWNER_ID/REPO@REPO_ID:...` -- rather than by name, so the trust
    policy has to match on IDs. Matching on names alone silently never matches
    and every assume fails with a generic "Not authorized".

      gh api users/NathanDeMaria --jq .id
  EOT
  type        = number
  default     = 5595197
}

variable "github_repository_id" {
  description = <<-EOT
    Numeric ID of the repository. See github_owner_id.

      gh api repos/NathanDeMaria/cassandra --jq .id
  EOT
  type        = number
  default     = 1184884301
}

variable "create_oidc_provider" {
  description = <<-EOT
    Create the GitHub Actions OIDC provider. Defaults false, like endgame and
    aws-batch-optimization: IAM permits exactly one provider per URL per
    account, and invisible-string creates the one in this account. If this
    account ever has none, set this true here and false there.
  EOT
  type        = bool
  default     = false
}

variable "state_bucket" {
  description = "Bucket holding terraform state. Plan needs write access for the lock file."
  type        = string
  default     = "nathan-terraform"
}

variable "state_key_prefix" {
  description = <<-EOT
    Key prefix within the state bucket that CI may lock and write. Matches the
    `key` in versions.tf; the trailing `*` in the policy covers the `.tflock`
    object `use_lockfile` writes beside it.
  EOT
  type        = string
  default     = "cassandra/jobs/terraform.tfstate"
}

variable "resource_name_prefix" {
  description = "Prefix for the IAM this stack creates. Scopes the apply role's IAM permissions."
  type        = string
  default     = "cassandra"
}

variable "ecr_repository_name" {
  description = <<-EOT
    The ECR repository the image workflow pushes to.

    Owned by the shared stack's `repos` module, not by this one -- named here
    only so the image role's policy can be scoped to it rather than to every
    repository in the account.
  EOT
  type        = string
  default     = "cassandra"
}

variable "shared_role_names" {
  description = <<-EOT
    Roles from the shared Batch stack that this one passes but does not manage.

    A Batch job definition is created with an execution role and an
    EventBridge schedule with a scheduler role, and creating either is an
    iam:PassRole on a role named by `aws-batch-optimization`, not by anything
    here. Listed by name rather than granting PassRole on `*`.
  EOT
  type        = list(string)
  default     = ["batch-execution-role", "batch-scheduler-role"]
}

variable "picks_summary_schedule" {
  description = "When the picks job's morning summary goes out: an EventBridge Scheduler cron expression in schedule_timezone."
  type        = string
  default     = "cron(0 8 * * ? *)"
}

variable "womens_picks_schedules" {
  description = "When the picks job looks at womens basketball's Kalshi books (`jobs.py picks --league womens`), besides after each morning's player ratings. EventBridge Scheduler cron expressions in schedule_timezone, keyed by a name for each schedule. On the half hour, so they don't start with football's on the hour or mens' at a quarter past: they share a lock."
  type        = map(string)
  default = {
    daily = "cron(30 * * * ? *)"
  }
}

variable "mens_picks_schedules" {
  description = "When the picks job looks at mens basketball's Kalshi books (`jobs.py picks --league mens`), besides after each morning's player ratings. EventBridge Scheduler cron expressions in schedule_timezone, keyed by a name for each schedule. At a quarter past, so they don't start with football's on the hour or womens' on the half hour: they share a lock."
  type        = map(string)
  default = {
    daily = "cron(15 * * * ? *)"
  }
}

variable "picks_schedules" {
  description = "When the picks job looks at the Kalshi books, besides after every ncaafb finals sweep. EventBridge Scheduler cron expressions in schedule_timezone, keyed by a name for each schedule."
  type        = map(string)
  default = {
    saturday  = "cron(0 14-23 ? * SAT *)"
    sunday    = "cron(0 * ? * SUN *)"
    weeknight = "cron(0 21-23 ? * TUE-FRI *)"
    overnight = "cron(0 0-9 ? * WED-SAT *)"
  }
}
