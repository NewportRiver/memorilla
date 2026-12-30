# Blood Language Reference

This file records only syntax verified in the pinned official `skills/blood/SKILL.md` and by compiler execution.

- `pub fn main() -> u8` declares an exported entry point returning an exit code.
- A failure clause follows the return type: `fails { std.sys.IoError }`.
- `let mut` is rejected as old syntax; use `let` for mutable locals.
- Statements are newline-separated.
- Host effects use `provide { std.sys.Host } { ... }`.
- Standard output uses `std.sys.Stdio.write_out(str)`.
- `?` propagates a declared failure.
- Single-file execution uses `blood run path/to/file.blood`.
- `std.os.args()[0]` is the first argument according to the official skill.
- Ownership forms include borrowed parameters, `mut` exclusive access, and `move` ownership transfer.

Unverified topics are intentionally not expanded here.
