# Shared helper for loading asset paths from assets/env.sh without overriding caller env.

load_env_defaults() {
    local env_path="$1"
    if [[ ! -f "${env_path}" ]]; then
        return 0
    fi
    local line var_name var_value
    while IFS= read -r line; do
        if [[ "${line}" =~ ^export[[:space:]]+([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]]; then
            var_name="${BASH_REMATCH[1]}"
            var_value="${BASH_REMATCH[2]}"
            var_value="${var_value#\"}"
            var_value="${var_value%\"}"
            if [[ -z "${!var_name:-}" ]]; then
                export "${var_name}=${var_value}"
            fi
        fi
    done < "${env_path}"
}
