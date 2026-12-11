resource "aws_sns_topic" "alarms" {
  name = "shopassist-alarms"
}

resource "aws_sns_topic_subscription" "alarm_email" {
  topic_arn = aws_sns_topic.alarms.arn
  protocol  = "email"
  endpoint  = var.alarm_email
}

# 5xx answers (the app's and the ALB's own, such as 502 when no task is healthy) as a share of
# all requests. With no traffic there is no data, which isn't an outage.
resource "aws_cloudwatch_metric_alarm" "http_5xx_rate" {
  alarm_name          = "shopassist-5xx-rate"
  alarm_description   = "More than 2% of requests got a 5xx for 10 minutes"
  comparison_operator = "GreaterThanThreshold"
  threshold           = 2
  evaluation_periods  = 2
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alarms.arn]
  ok_actions          = [aws_sns_topic.alarms.arn]

  metric_query {
    id          = "rate"
    label       = "5xx (%)"
    expression  = "100 * (FILL(target_5xx, 0) + FILL(alb_5xx, 0)) / requests"
    return_data = true
  }

  metric_query {
    id = "target_5xx"

    metric {
      namespace   = "AWS/ApplicationELB"
      metric_name = "HTTPCode_Target_5XX_Count"
      dimensions  = { LoadBalancer = aws_lb.main.arn_suffix }
      period      = 300
      stat        = "Sum"
    }
  }

  metric_query {
    id = "alb_5xx"

    metric {
      namespace   = "AWS/ApplicationELB"
      metric_name = "HTTPCode_ELB_5XX_Count"
      dimensions  = { LoadBalancer = aws_lb.main.arn_suffix }
      period      = 300
      stat        = "Sum"
    }
  }

  metric_query {
    id = "requests"

    metric {
      namespace   = "AWS/ApplicationELB"
      metric_name = "RequestCount"
      dimensions  = { LoadBalancer = aws_lb.main.arn_suffix }
      period      = 300
      stat        = "Sum"
    }
  }
}

# `llm.cost_usd` is written by the API as an EMF log line per model call (observability/metrics.py).
resource "aws_cloudwatch_metric_alarm" "llm_daily_cost" {
  alarm_name          = "shopassist-llm-daily-cost"
  alarm_description   = "LLM spend over the last 24 hours is above the daily budget"
  namespace           = "ShopAssist"
  metric_name         = "llm.cost_usd"
  statistic           = "Sum"
  period              = 86400
  evaluation_periods  = 1
  comparison_operator = "GreaterThanThreshold"
  threshold           = var.daily_llm_budget_usd
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alarms.arn]
}

# Turns stream over HTTP 200 SSE, so provider outages, timeouts and mid-turn failures never
# increment ALB 5xx. Watch the `turn.outcome` EMF error dimensions directly instead.
resource "aws_cloudwatch_metric_alarm" "turn_errors" {
  alarm_name          = "shopassist-turn-errors"
  alarm_description   = "3 or more chat turns failed in 5 minutes (LLM outage, timeout or internal error)"
  comparison_operator = "GreaterThanThreshold"
  threshold           = 2
  evaluation_periods  = 1
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alarms.arn]
  ok_actions          = [aws_sns_topic.alarms.arn]

  metric_query {
    id          = "errors"
    label       = "Failed turns"
    expression  = "FILL(llm_unavailable, 0) + FILL(turn_timeout, 0) + FILL(internal, 0)"
    return_data = true
  }

  metric_query {
    id = "llm_unavailable"

    metric {
      namespace   = "ShopAssist"
      metric_name = "turn.outcome"
      dimensions  = { outcome = "llm_unavailable" }
      period      = 300
      stat        = "Sum"
    }
  }

  metric_query {
    id = "turn_timeout"

    metric {
      namespace   = "ShopAssist"
      metric_name = "turn.outcome"
      dimensions  = { outcome = "turn_timeout" }
      period      = 300
      stat        = "Sum"
    }
  }

  metric_query {
    id = "internal"

    metric {
      namespace   = "ShopAssist"
      metric_name = "turn.outcome"
      dimensions  = { outcome = "internal" }
      period      = 300
      stat        = "Sum"
    }
  }
}
