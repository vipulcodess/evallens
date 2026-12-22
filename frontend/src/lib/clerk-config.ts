/**
 * Helpers for detecting whether Clerk environment variables are configured.
 * Allows local builds and container smoke checks to run gracefully when keys
 * are omitted, while enabling full Clerk middleware when valid keys are set.
 */

export function isClerkPublishableKeyValid(
  key: string | undefined = process.env.NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY,
): boolean {
  if (!key) return false;
  const trimmed = key.trim();
  return (
    (trimmed.startsWith("pk_test_") || trimmed.startsWith("pk_live_")) &&
    !trimmed.includes("your_publishable_key") &&
    !trimmed.includes("placeholder") &&
    trimmed.length > 16
  );
}

export function isClerkServerConfigured(): boolean {
  const secret = process.env.CLERK_SECRET_KEY?.trim();
  return (
    isClerkPublishableKeyValid() &&
    Boolean(
      secret &&
        (secret.startsWith("sk_test_") || secret.startsWith("sk_live_")) &&
        !secret.includes("your_secret_key") &&
        !secret.includes("placeholder") &&
        secret.length > 16,
    )
  );
}
