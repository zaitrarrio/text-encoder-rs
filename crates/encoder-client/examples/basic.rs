//! Run against a local mock service:
//!   cargo run --release -p encoder-server --no-default-features
//!   cargo run --release -p encoder-client --example basic

use encoder_client::{redis_cache, EmbeddingClient};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let url = std::env::var("ENCODER_URL").unwrap_or_else(|_| "http://127.0.0.1:8790".into());
    let mut client = EmbeddingClient::new(&url)?;
    if let Ok(host) = std::env::var("REDIS_HOST") {
        client = client.with_redis(redis_cache(&host, 6379));
    }
    if let Ok(token) = std::env::var("AUTH_TOKEN") {
        client = client.with_auth_token(token);
    }
    println!("health: {}", client.health()?);
    let prompt = "a red fox in a green meadow at dawn";
    println!(
        "prefetch: {}",
        client.prefetch(prompt, "umt5-xxl/wan@v1", "default")?
    );
    let (emb, source) = client.get(prompt, "umt5-xxl/wan@v1", "default", Some(512))?;
    println!("embedding [{}, {}] source={source}", emb.tokens, emb.dim);
    let (_, source) = client.get(prompt, "umt5-xxl/wan@v1", "default", Some(512))?;
    println!("second fetch source={source}");
    println!("metrics: {}", client.metrics()?);
    Ok(())
}
