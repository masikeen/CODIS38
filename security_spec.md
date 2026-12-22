# Security Specification — CODIS 18 (SDIS 38)

## Data Invariants
1. `users/{userId}` can only be read, created, or updated by the verified owner (`request.auth.uid == userId && request.auth.token.email_verified == true`).
2. `users/{userId}` stores PII (`email`) — no blanket `isSignedIn()` reads and no `list` queries allowed on `/users`.
3. `users/{userId}/interventions/{interventionId}` requires the parent `/users/{userId}` document to exist, requires `ownerId == request.auth.uid == userId`, and bounds every score field to its official barème (`base <= 20`, `fiche <= 40`, `engins <= 25`, `questions <= 10`, `evaluation <= 5`, `total <= 100`).
4. Timestamps (`createdAt`, `updatedAt`) MUST equal `request.time`.
5. No shadow fields or undocumented keys are accepted on create or update (`hasAll`/`hasOnly` + `affectedKeys().hasOnly(...)`).
6. Interventions are immutable audit records once created (no client `update`).
7. On `users/{userId}` updates, `uid`, `email`, and `createdAt` are immutable; `xp` can only increase or remain equal within `[0, 10000000]` and at most `+100` per update delta.

## Dirty Dozen Adversarial Payloads
1. Unauthenticated read of `/users/abc`.
2. User A reading `/users/userB` (PII leak).
3. User A listing `/users` collection.
4. User A creating `/users/userA` with unverified email.
5. Shadow field injection: `isAdmin: true` on `/users/userA` create.
6. Spoofed `createdAt` timestamp from client clock instead of `request.time`.
7. User A updating `xp` from `320` to `999999` in a single write.
8. User A mutating `email` or `uid` on profile update.
9. Orphaned intervention created without parent `/users/{userId}` doc.
10. Intervention with `ownerId` pointing to another user.
11. Intervention with invalid `pack: "octa"` or `scoreTotal: 150`.
12. Poisoned 1.5KB document ID string on `interventionId`.
