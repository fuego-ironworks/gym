# Require a single unambiguous label. No substring hits or silent exclusions.
{ response = response " " tolower($0) }
END {
    gsub(/^[[:space:]]+|[[:space:]]+$/, "", response)
    sub(/[.]$/, "", response)
    print (response == "yes" || response == "no") ? response : "unresolved"
}
