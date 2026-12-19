use ash::vk;

pub struct QueryPool {
    pub(crate) raw: vk::QueryPool,
    pub(crate) query_count: u32,
}

impl QueryPool {
    pub fn query_count(&self) -> u32 {
        self.query_count
    }

    pub fn timestamp_period(&self) -> f32 {
        crate::CONTEXT.get().expect("Not initialized").device.timestamp_period
    }

    fn checked_range(&self, first_query: u32, query_count: u32) -> Result<(), crate::SgpuError> {
        match first_query.checked_add(query_count) {
            Some(end) if end <= self.query_count => Ok(()),
            _ => Err(crate::SgpuError::invalid(format!("query range {}..+{} is outside the pool's {} queries", first_query, query_count, self.query_count))),
        }
    }

    pub fn get_timestamps(&self, first_query: u32, query_count: u32) -> Result<Vec<u64>, crate::SgpuError> {
        self.checked_range(first_query, query_count)?;
        let ctx = crate::CONTEXT.get().ok_or(crate::SgpuError::NotInitialized)?;

        let mut data = vec![0u64; query_count as usize];
        ctx.device.get_query_results_u64(self.raw, first_query, &mut data)?;
        Ok(data)
    }

    pub fn get_timestamps_ns(&self, first_query: u32, query_count: u32) -> Result<Vec<f64>, crate::SgpuError> {
        let period = self.timestamp_period() as f64;
        let ticks = self.get_timestamps(first_query, query_count)?;
        Ok(ticks.into_iter().map(|ticks| ticks as f64 * period).collect())
    }
}

impl Drop for QueryPool {
    fn drop(&mut self) {
        if let Some(ctx) = crate::CONTEXT.get() {
            ctx.destroy_query_pool(self.raw);
        }
    }
}
