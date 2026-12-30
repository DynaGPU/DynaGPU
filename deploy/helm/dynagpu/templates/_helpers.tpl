{{- define "dynagpu.name" -}}
{{- .Release.Name | trunc 50 | trimSuffix "-" -}}-agent
{{- end -}}

{{- define "dynagpu.labels" -}}
app.kubernetes.io/name: dynagpu-agent
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version }}
{{- end -}}

{{- define "dynagpu.selectorLabels" -}}
app.kubernetes.io/name: dynagpu-agent
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{/* The agent's configuration file. What the chart must control comes last, so config cannot override it. */}}
{{- define "dynagpu.config" -}}
{{- $fixed := dict
      "shareSource" "kubernetes"
      "socket" (printf "%s/agent.sock" (.Values.hostPaths.socketDir | trimSuffix "/"))
      "shimHostDir" .Values.hostPaths.shimDir
      "nriSocket" (printf "%s/nri.sock" (.Values.hostPaths.nriDir | trimSuffix "/")) -}}
{{- if .Values.metrics.enabled -}}
{{- $_ := set $fixed "metricsAddr" (printf ":%d" (int .Values.metrics.port)) -}}
{{- end -}}
{{- if .Values.claimStatus.enabled -}}
{{- if not .Values.claimStatus.drivers -}}
{{- fail "claimStatus.enabled needs claimStatus.drivers: the DRA drivers whose GPUs carry shares, for example {gpu.nvidia.com}" -}}
{{- end -}}
{{- $_ := set $fixed "claimStatus" true -}}
{{- end -}}
{{- merge $fixed (deepCopy .Values.config) | toPrettyJson -}}
{{- end -}}
