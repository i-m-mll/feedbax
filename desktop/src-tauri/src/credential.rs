//! Custody of account secrets in the login Keychain: one generic-password item per account, under the app's
//! bundle identifier, so a fixture install keeps its own. Only this launcher reads or writes them.

use serde::{Deserialize, Serialize};
use std::io::{self, Read, Write};

const ACCOUNTS: [&str; 1] = ["runpod"];
const ERR_SEC_ITEM_NOT_FOUND: i32 = -25300;

pub trait Store {
    fn read(&self, account: &str) -> crate::service::Result<Option<Vec<u8>>>;
    fn write(&self, account: &str, secret: &[u8]) -> crate::service::Result<()>;
    fn delete(&self, account: &str) -> crate::service::Result<()>;
}

struct Keychain {
    service: String,
}

impl Store for Keychain {
    fn read(&self, account: &str) -> crate::service::Result<Option<Vec<u8>>> {
        match security_framework::passwords::get_generic_password(&self.service, account) {
            Ok(secret) => Ok(Some(secret)),
            Err(error) if error.code() == ERR_SEC_ITEM_NOT_FOUND => Ok(None),
            Err(error) => Err(format!("The Keychain refused to read the {account} credential: {error}").into()),
        }
    }

    fn write(&self, account: &str, secret: &[u8]) -> crate::service::Result<()> {
        security_framework::passwords::set_generic_password(&self.service, account, secret)
            .map_err(|error| format!("The Keychain refused to keep the {account} credential: {error}").into())
    }

    fn delete(&self, account: &str) -> crate::service::Result<()> {
        match security_framework::passwords::delete_generic_password(&self.service, account) {
            Err(error) if error.code() != ERR_SEC_ITEM_NOT_FOUND => {
                Err(format!("The Keychain refused to remove the {account} credential: {error}").into())
            }
            _ => Ok(()),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Written {
    secret: String,
}

#[derive(Serialize)]
struct ReadSecret {
    secret: Option<String>,
}

#[derive(Serialize)]
struct Changed {
    status: &'static str,
}

fn respond(
    store: &impl Store,
    operation: &str,
    account: &str,
    input: impl Read,
    mut output: impl Write,
) -> crate::service::Result<()> {
    if !ACCOUNTS.contains(&account) {
        return Err("Unknown Studio credential".into());
    }
    match operation {
        "read" => {
            let secret = store
                .read(account)?
                .map(String::from_utf8)
                .transpose()
                .map_err(|_| "The stored Studio credential is not text")?;
            serde_json::to_writer(&mut output, &ReadSecret { secret })?;
        }
        "write" => {
            let written: Written = serde_json::from_reader(input.take(4096))?;
            if written.secret.is_empty()
                || written.secret.len() > 1024
                || written.secret.chars().any(|c| c.is_control() || c.is_whitespace())
            {
                return Err("Invalid Studio credential".into());
            }
            store.write(account, written.secret.as_bytes())?;
            serde_json::to_writer(&mut output, &Changed { status: "stored" })?;
        }
        "delete" => {
            store.delete(account)?;
            serde_json::to_writer(&mut output, &Changed { status: "deleted" })?;
        }
        _ => return Err("Unknown Studio credential operation".into()),
    }
    Ok(())
}

/// `service credential <read|write|delete> <account>`: a written secret arrives on stdin, a read one leaves on stdout.
pub fn credential(service: String, args: &[&str]) -> crate::service::Result<()> {
    let [operation, account] = args else {
        return Err("Usage: service credential <read|write|delete> <account>".into());
    };
    respond(
        &Keychain { service },
        operation,
        account,
        io::stdin().lock(),
        io::stdout().lock(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    #[derive(Default)]
    struct Memory(RefCell<BTreeMap<String, Vec<u8>>>);

    impl Store for Memory {
        fn read(&self, account: &str) -> crate::service::Result<Option<Vec<u8>>> {
            Ok(self.0.borrow().get(account).cloned())
        }
        fn write(&self, account: &str, secret: &[u8]) -> crate::service::Result<()> {
            self.0.borrow_mut().insert(account.into(), secret.into());
            Ok(())
        }
        fn delete(&self, account: &str) -> crate::service::Result<()> {
            self.0.borrow_mut().remove(account);
            Ok(())
        }
    }

    fn run(store: &Memory, operation: &str, account: &str, input: &str) -> crate::service::Result<String> {
        let mut output = Vec::new();
        respond(store, operation, account, input.as_bytes(), &mut output)?;
        Ok(String::from_utf8(output).unwrap())
    }

    #[test]
    fn a_written_secret_is_read_back_until_deleted() {
        let store = Memory::default();
        assert_eq!(run(&store, "read", "runpod", "").unwrap(), r#"{"secret":null}"#);
        run(&store, "write", "runpod", r#"{"secret":"rpa_fixture"}"#).unwrap();
        assert_eq!(run(&store, "read", "runpod", "").unwrap(), r#"{"secret":"rpa_fixture"}"#);
        run(&store, "delete", "runpod", "").unwrap();
        run(&store, "delete", "runpod", "").unwrap();
        assert_eq!(run(&store, "read", "runpod", "").unwrap(), r#"{"secret":null}"#);
    }

    #[test]
    fn unknown_accounts_and_malformed_secrets_are_refused() {
        let store = Memory::default();
        assert!(run(&store, "read", "aws", "").is_err());
        for input in [
            r#"{"secret":""}"#,
            r#"{"secret":"two words"}"#,
            r#"{"secret":"line\n"}"#,
            r#"{"secret":"k","extra":1}"#,
        ] {
            assert!(run(&store, "write", "runpod", input).is_err(), "{input}");
        }
        assert!(store.0.borrow().is_empty());
    }
}
