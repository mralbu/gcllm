The git repository at `/app` has changes staged for commit.

Commit them with a good commit message:

- Read the staged changes (`git -C /app diff --staged`) to understand what they do.
- Create exactly one commit that holds exactly the staged changes. Do not modify, add or
  remove any file, and do not amend the existing commit.
- The first line of the message summarizes the change in the imperative mood, in at most
  72 characters. Add a body, after an empty line, only if the change needs explaining.
- Say what this change does: everything the message states must be true of the diff, and a
  generic message such as "Update files" is not good enough.
