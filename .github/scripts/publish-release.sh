#!/usr/bin/env sh
set -eu

if [ "$#" -lt 2 ]; then
  echo "::error::Usage: publish-release.sh <tag> <notes-file> [asset...]" >&2
  exit 1
fi

tag=$1
notes=$2
shift 2

if [ ! -f "$notes" ] || ! grep -q '[^[:space:]]' "$notes"; then
  echo "::error::Release notes file is missing or blank: $notes" >&2
  exit 1
fi

lookup_state() {
  if ! api_json=$(gh api --paginate "repos/{owner}/{repo}/releases"); then
    echo "::error::Failed to query GitHub releases for $tag" >&2
    return 1
  fi
  if ! raw=$(printf '%s\n' "$api_json" | jq -s -r --arg tag "$tag" '
    ([.[] | .[] | select(.tag_name == $tag)]) as $matches |
    ($matches | map(select(.draft == true) | .id | tostring) | join(" ")) as $draft_ids |
    if ($matches | any(.draft == false)) then
      if ($draft_ids | length) > 0 then
        "published:" + $draft_ids
      else
        "published"
      end
    elif ($draft_ids | length) > 0 then
      "draft:" + $draft_ids
    else
      "none"
    end
  '); then
    echo "::error::Failed to parse GitHub releases for $tag" >&2
    return 1
  fi
  printf '%s\n' "$raw"
}

for attempt in 1 2; do
  state=$(lookup_state)
  case "$state" in
    published)
      echo "Release $tag is already published; skipping."
      exit 0
      ;;
    published:*)
      draft_ids=${state#published:}
      for draft_id in $draft_ids; do
        echo "Removing leftover draft release for already-published $tag (id: $draft_id)."
        gh api -X DELETE "repos/{owner}/{repo}/releases/${draft_id}"
      done
      echo "Release $tag is already published; skipping."
      exit 0
      ;;
    draft:*)
      draft_ids=${state#draft:}
      for draft_id in $draft_ids; do
        echo "Removing leftover draft release for $tag (id: $draft_id)."
        gh api -X DELETE "repos/{owner}/{repo}/releases/${draft_id}"
      done
      ;;
  esac

  if gh release create "$tag" "$@" --verify-tag --title "$tag" --notes-file "$notes"; then
    echo "Published release $tag."
    exit 0
  fi
  echo "Release attempt $attempt for $tag failed." >&2
done

echo "::error::Could not publish release $tag after 2 attempts." >&2
exit 1
