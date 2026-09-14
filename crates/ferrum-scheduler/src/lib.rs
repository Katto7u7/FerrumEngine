use std::{
    error::Error,
    fmt,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub type SchedulerResult<T> = Result<T, SchedulerError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerConfig {
    pub max_active_sequences: usize,
    pub queue_capacity: usize,
    pub max_prompt_tokens: usize,
    pub max_new_tokens: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmissionRequest {
    pub prompt_tokens: usize,
    pub max_new_tokens: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerSnapshot {
    pub active_sequences: usize,
    pub queued_requests: usize,
    pub max_active_sequences: usize,
    pub queue_capacity: usize,
    pub admitted_total: u64,
    pub rejected_total: u64,
    pub cancelled_queued_total: u64,
}

#[derive(Debug)]
pub struct ScheduledRequest {
    request_id: u64,
    sequence_id: u64,
    queue_wait: Duration,
    counters: Arc<SchedulerCounters>,
    _active_slot: OwnedSemaphorePermit,
}

#[derive(Debug, Clone)]
pub struct GenerationScheduler {
    inner: Arc<SchedulerInner>,
}

#[derive(Debug)]
struct SchedulerInner {
    config: SchedulerConfig,
    active_slots: Arc<Semaphore>,
    queue_slots: Arc<Semaphore>,
    counters: Arc<SchedulerCounters>,
    next_request_id: AtomicU64,
    next_sequence_id: AtomicU64,
}

#[derive(Debug, Default)]
struct SchedulerCounters {
    active_sequences: AtomicUsize,
    queued_requests: AtomicUsize,
    admitted_total: AtomicU64,
    rejected_total: AtomicU64,
    cancelled_queued_total: AtomicU64,
}

struct QueueGuard {
    _queue_slot: OwnedSemaphorePermit,
    counters: Arc<SchedulerCounters>,
    cancelled_on_drop: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchedulerError {
    InvalidConfig(&'static str),
    QueueFull,
    PromptTooLong { actual: usize, max: usize },
    MaxNewTokensTooLarge { actual: usize, max: usize },
    EmptyPrompt,
    Closed,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_active_sequences: 1,
            queue_capacity: 1,
            max_prompt_tokens: usize::MAX,
            max_new_tokens: usize::MAX,
        }
    }
}

impl GenerationScheduler {
    pub fn new(config: SchedulerConfig) -> SchedulerResult<Self> {
        validate_config(config)?;

        Ok(Self {
            inner: Arc::new(SchedulerInner {
                config,
                active_slots: Arc::new(Semaphore::new(config.max_active_sequences)),
                queue_slots: Arc::new(Semaphore::new(config.queue_capacity)),
                counters: Arc::new(SchedulerCounters::default()),
                next_request_id: AtomicU64::new(1),
                next_sequence_id: AtomicU64::new(1),
            }),
        })
    }

    pub async fn admit(&self, request: AdmissionRequest) -> SchedulerResult<ScheduledRequest> {
        self.validate_request(request)?;

        let queue_slot = match self.inner.queue_slots.clone().try_acquire_owned() {
            Ok(slot) => slot,
            Err(_) => {
                self.inner
                    .counters
                    .rejected_total
                    .fetch_add(1, Ordering::Relaxed);
                return Err(SchedulerError::QueueFull);
            }
        };

        self.inner
            .counters
            .queued_requests
            .fetch_add(1, Ordering::Relaxed);
        let mut queue_guard = QueueGuard {
            _queue_slot: queue_slot,
            counters: self.inner.counters.clone(),
            cancelled_on_drop: true,
        };
        let queued_at = Instant::now();

        let active_slot = self
            .inner
            .active_slots
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| SchedulerError::Closed)?;
        queue_guard.cancelled_on_drop = false;
        drop(queue_guard);

        let request_id = self.inner.next_request_id.fetch_add(1, Ordering::Relaxed);
        let sequence_id = self.inner.next_sequence_id.fetch_add(1, Ordering::Relaxed);

        self.inner
            .counters
            .active_sequences
            .fetch_add(1, Ordering::Relaxed);
        self.inner
            .counters
            .admitted_total
            .fetch_add(1, Ordering::Relaxed);

        Ok(ScheduledRequest {
            request_id,
            sequence_id,
            queue_wait: queued_at.elapsed(),
            counters: self.inner.counters.clone(),
            _active_slot: active_slot,
        })
    }

    pub fn snapshot(&self) -> SchedulerSnapshot {
        SchedulerSnapshot {
            active_sequences: self.inner.counters.active_sequences.load(Ordering::Relaxed),
            queued_requests: self.inner.counters.queued_requests.load(Ordering::Relaxed),
            max_active_sequences: self.inner.config.max_active_sequences,
            queue_capacity: self.inner.config.queue_capacity,
            admitted_total: self.inner.counters.admitted_total.load(Ordering::Relaxed),
            rejected_total: self.inner.counters.rejected_total.load(Ordering::Relaxed),
            cancelled_queued_total: self
                .inner
                .counters
                .cancelled_queued_total
                .load(Ordering::Relaxed),
        }
    }

    fn validate_request(&self, request: AdmissionRequest) -> SchedulerResult<()> {
        if request.prompt_tokens == 0 {
            return Err(SchedulerError::EmptyPrompt);
        }

        if request.prompt_tokens > self.inner.config.max_prompt_tokens {
            return Err(SchedulerError::PromptTooLong {
                actual: request.prompt_tokens,
                max: self.inner.config.max_prompt_tokens,
            });
        }

        if request.max_new_tokens > self.inner.config.max_new_tokens {
            return Err(SchedulerError::MaxNewTokensTooLarge {
                actual: request.max_new_tokens,
                max: self.inner.config.max_new_tokens,
            });
        }

        Ok(())
    }
}

impl ScheduledRequest {
    pub fn request_id(&self) -> u64 {
        self.request_id
    }

    pub fn sequence_id(&self) -> u64 {
        self.sequence_id
    }

    pub fn queue_wait(&self) -> Duration {
        self.queue_wait
    }
}

impl Drop for ScheduledRequest {
    fn drop(&mut self) {
        self.counters
            .active_sequences
            .fetch_sub(1, Ordering::Relaxed);
    }
}

impl Drop for QueueGuard {
    fn drop(&mut self) {
        self.counters
            .queued_requests
            .fetch_sub(1, Ordering::Relaxed);
        if self.cancelled_on_drop {
            self.counters
                .cancelled_queued_total
                .fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl fmt::Display for SchedulerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "invalid scheduler config: {message}"),
            Self::QueueFull => f.write_str("generation queue is full"),
            Self::PromptTooLong { actual, max } => {
                write!(f, "prompt has {actual} tokens but limit is {max}")
            }
            Self::MaxNewTokensTooLarge { actual, max } => {
                write!(f, "max_new_tokens is {actual} but limit is {max}")
            }
            Self::EmptyPrompt => f.write_str("prompt must contain at least one token"),
            Self::Closed => f.write_str("scheduler was closed"),
        }
    }
}

impl Error for SchedulerError {}

fn validate_config(config: SchedulerConfig) -> SchedulerResult<()> {
    if config.max_active_sequences == 0 {
        return Err(SchedulerError::InvalidConfig(
            "max_active_sequences must be greater than zero",
        ));
    }
    if config.queue_capacity == 0 {
        return Err(SchedulerError::InvalidConfig(
            "queue_capacity must be greater than zero",
        ));
    }
    if config.max_prompt_tokens == 0 {
        return Err(SchedulerError::InvalidConfig(
            "max_prompt_tokens must be greater than zero",
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::time::{sleep, timeout};

    fn scheduler() -> GenerationScheduler {
        GenerationScheduler::new(SchedulerConfig {
            max_active_sequences: 1,
            queue_capacity: 1,
            max_prompt_tokens: 8,
            max_new_tokens: 4,
        })
        .unwrap()
    }

    #[tokio::test]
    async fn admitted_request_tracks_active_sequence() {
        let scheduler = scheduler();
        let request = scheduler
            .admit(AdmissionRequest {
                prompt_tokens: 2,
                max_new_tokens: 2,
            })
            .await
            .unwrap();

        let snapshot = scheduler.snapshot();
        assert_eq!(request.request_id(), 1);
        assert_eq!(request.sequence_id(), 1);
        assert_eq!(snapshot.active_sequences, 1);
        assert_eq!(snapshot.queued_requests, 0);
        assert_eq!(snapshot.admitted_total, 1);

        drop(request);
        assert_eq!(scheduler.snapshot().active_sequences, 0);
    }

    #[tokio::test]
    async fn full_queue_is_rejected_without_waiting() {
        let scheduler = scheduler();
        let active = scheduler
            .admit(AdmissionRequest {
                prompt_tokens: 1,
                max_new_tokens: 1,
            })
            .await
            .unwrap();
        let queued_scheduler = scheduler.clone();
        let queued = tokio::spawn(async move {
            queued_scheduler
                .admit(AdmissionRequest {
                    prompt_tokens: 1,
                    max_new_tokens: 1,
                })
                .await
        });

        wait_for_queued(&scheduler, 1).await;
        let rejected = scheduler
            .admit(AdmissionRequest {
                prompt_tokens: 1,
                max_new_tokens: 1,
            })
            .await
            .unwrap_err();

        assert_eq!(rejected, SchedulerError::QueueFull);
        assert_eq!(scheduler.snapshot().rejected_total, 1);

        drop(active);
        let queued_request = queued.await.unwrap().unwrap();
        drop(queued_request);
    }

    #[tokio::test]
    async fn cancelling_queued_request_releases_capacity() {
        let scheduler = scheduler();
        let active = scheduler
            .admit(AdmissionRequest {
                prompt_tokens: 1,
                max_new_tokens: 1,
            })
            .await
            .unwrap();
        let queued_scheduler = scheduler.clone();
        let queued = tokio::spawn(async move {
            queued_scheduler
                .admit(AdmissionRequest {
                    prompt_tokens: 1,
                    max_new_tokens: 1,
                })
                .await
        });

        wait_for_queued(&scheduler, 1).await;
        queued.abort();
        wait_for_queued(&scheduler, 0).await;

        assert_eq!(scheduler.snapshot().cancelled_queued_total, 1);

        let replacement_scheduler = scheduler.clone();
        let replacement = tokio::spawn(async move {
            replacement_scheduler
                .admit(AdmissionRequest {
                    prompt_tokens: 1,
                    max_new_tokens: 1,
                })
                .await
        });
        wait_for_queued(&scheduler, 1).await;

        drop(active);
        let request = timeout(Duration::from_secs(1), replacement)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        drop(request);
    }

    #[tokio::test]
    async fn admission_validates_limits() {
        let scheduler = scheduler();

        assert_eq!(
            scheduler
                .admit(AdmissionRequest {
                    prompt_tokens: 0,
                    max_new_tokens: 1,
                })
                .await
                .unwrap_err(),
            SchedulerError::EmptyPrompt
        );
        assert_eq!(
            scheduler
                .admit(AdmissionRequest {
                    prompt_tokens: 9,
                    max_new_tokens: 1,
                })
                .await
                .unwrap_err(),
            SchedulerError::PromptTooLong { actual: 9, max: 8 }
        );
        assert_eq!(
            scheduler
                .admit(AdmissionRequest {
                    prompt_tokens: 1,
                    max_new_tokens: 5,
                })
                .await
                .unwrap_err(),
            SchedulerError::MaxNewTokensTooLarge { actual: 5, max: 4 }
        );
    }

    async fn wait_for_queued(scheduler: &GenerationScheduler, expected: usize) {
        timeout(Duration::from_secs(1), async {
            loop {
                if scheduler.snapshot().queued_requests == expected {
                    break;
                }
                sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
    }
}
